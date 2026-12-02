"""Defect Investigator: an agent that decides for itself how to investigate an alert.

The brief pipeline in graph.py always runs the same four steps. The Investigator instead plans: it
looks at the alert, picks one of the seven tools in tools.py, reads the result, and decides again
(reflects) until it has enough evidence or hits a limit. Then it writes a cited brief that the
verifier checks claim by claim.

    start ─► plan ─► act ─► reflect ─► act ─► ... ─► write ─► verify ─► publish
                                                       ▲         │
                                                       └ retry ──┘  (at most 2 drafts, with the reasons)

Limits (vroomcheck.config): at most INVESTIGATOR_MAX_TOOL_CALLS tool calls, INVESTIGATOR_TOKEN_BUDGET
LLM tokens and INVESTIGATOR_TIME_LIMIT_SECONDS per run, and it stops after three failed tool calls
in a row. Every plan, tool call and reflection is a row in ML.AGENT_RUNS with the agent's reason, and
the brief is saved per run in ML.BRIEF_RUNS, so the Agent Console can replay the whole investigation.

    python -m vroomcheck.agents.investigator TOYOTA__TACOMA__001
"""
from __future__ import annotations

import functools
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from vroomcheck import config
from vroomcheck.agents import llm, runlog, tools
from vroomcheck.agents.graph import _template_draft, final_summary, route_after_verify, verifier_agent
from vroomcheck.services import queries as q

log = logging.getLogger(__name__)
MAX_FAILURES = 3            # failed tool calls in a row before the investigation stops
SEED_COMPLAINTS = 3        # typical complaints read at the start, so the planner knows the failure
# What a thorough investigation establishes, and the tools that can answer each question.
QUESTIONS = [
    ("which model years are affected", {"affected_model_years"}),
    ("how severe it is (crashes, fires, injuries, deaths)", {"harm_counts"}),
    ("whether similar defects were recalled before, by any manufacturer", {"similar_recalls"}),
    ("whether the manufacturer issued service bulletins, or NHTSA opened an investigation",
     {"related_tsbs", "related_investigations"}),
    ("whether this vehicle's complaint share for the component is rising against the fleet", {"p_score_history"}),
    ("what else owners report beyond the typical complaints (conditions, mileage, model years)",
     {"search_complaints"}),
]
EVIDENCE_TEXT_CHARS = 300   # per record, in the writer's prompt


class InvestigationState(TypedDict, total=False):
    run_id: str
    cluster_id: str
    alert: dict                     # the alert's statistics, stated without citation
    evidence: dict[str, dict]       # citable records: C- complaints, R- recalls, T- bulletins, I- investigations
    findings: dict[str, Any]        # tool results that are numbers rather than documents (years, harm, P-score)
    history: list[dict]             # each tool call: tool, args, reason, short result
    decision: dict                  # the planner's latest decision
    tool_calls: int
    failures: int
    tokens: int
    started: float
    stop_reason: str
    draft: dict
    draft_model: str
    attempts: int
    feedback: str
    verification: dict
    brief: dict
    trace: list[str]


def _plain(d: dict) -> dict:
    """JSON-safe copy (numpy numbers and timestamps become plain values)."""
    return json.loads(json.dumps(d, default=str))


def _trace(state: InvestigationState, msg: str) -> list[str]:
    log.info(msg)
    return state.get("trace", []) + [msg]


# ---------------------------------------------------------------- tool catalogue for the planner
def _catalogue() -> str:
    lines = []
    for spec in tools.TOOL_SPECS:
        f = spec["function"]
        props, req = f["parameters"].get("properties", {}), set(f["parameters"].get("required", []))
        args = ", ".join(f"{p}{'*' if p in req else ''}" for p in props)
        lines.append(f"- {f['name']}({args}): {' '.join(f['description'].split())}")
    return "\n".join(lines) + "\n(* = required)"


# ---------------------------------------------------------------- what a tool result adds
_TYPES = {"C": "complaint", "R": "recall", "T": "service_bulletin", "I": "investigation"}


def _absorb(name: str, result: dict, evidence: dict, findings: dict) -> tuple[dict, dict]:
    """Add citable records to the evidence and numeric results to the findings."""
    evidence, findings = dict(evidence), dict(findings)
    if "error" in result:
        return evidence, findings
    lists = {k: v for k, v in result.items() if isinstance(v, list) and v and isinstance(v[0], dict) and "id" in v[0]}
    for items in lists.values():
        for it in items:
            rid = str(it["id"])
            rec = {k: v for k, v in it.items() if k != "id"}
            rec["type"] = _TYPES.get(rid[:1], "record")
            if rec["type"] == "recall":     # the verifier reads "text": give recalls their defect and consequence
                rec["text"] = f"{it.get('defect', '')} Consequence: {it.get('consequence', '')}".strip()
            evidence.setdefault(rid, rec)
    if not lists and name in ("affected_model_years", "harm_counts", "p_score_history"):
        r = dict(result)
        if name == "p_score_history" and "months" in r:
            r["months"] = r["months"][-12:]
        findings[name] = r
    return evidence, findings


def _digest(name: str, result: dict) -> str:
    """A short description of a tool result for the planner's next decision (keeps prompts small)."""
    if "error" in result:
        return f"ERROR: {result['error']}"
    if name == "harm_counts":      # its "complaints" is a count, not a list
        return (f"{result['complaints']} complaints: {result['crashes']} crashes, {result['fires']} fires, "
                f"{result['injured']} injured, {result['deaths']} deaths")
    if isinstance(result.get("complaints"), list) and result["complaints"]:
        rows = result["complaints"]
        return f"{len(rows)} complaints, e.g. " + "; ".join(
            f"{c['id']} ({c['vehicle']}{', crash' if c.get('crash') else ''}{', fire' if c.get('fire') else ''}"
            f"{', injured' if c.get('injured') else ''}): {c['text'][:90]}" for c in rows[:4])
    if result.get("recalls"):
        return f"{len(result['recalls'])} recalls: " + "; ".join(
            f"{r['id']} (similarity {r['similarity']}, {r['makes']}): {r['defect'][:80]}" for r in result["recalls"][:4])
    if result.get("bulletins"):
        return f"{len(result['bulletins'])} bulletins: " + "; ".join(
            f"{b['id']} ({b['date']}): {b['text'][:80]}" for b in result["bulletins"][:4])
    if result.get("investigations"):
        return f"{len(result['investigations'])} investigations: " + "; ".join(
            f"{i['id']} ({i['type']}, opened {i['opened']}, recall {i['led_to_recall'] or 'none'}): {i['subject'][:70]}"
            for i in result["investigations"][:4])
    if name == "affected_model_years":
        return f"elevated model years: {result.get('elevated_years') or 'none'}" + \
               (f" ({result['note']})" if result.get("note") else "")
    if name == "p_score_history":
        if "months" in result:
            last = result["months"][-6:]
            return (f"{result['component']}: last 6 months P = {[m['p'] for m in last]}, "
                    f"flagged = {[m['flagged'] for m in last]}, events = {len(result['events'])}")
        return "most elevated components: " + "; ".join(
            f"{c['component']} P={c['p']}{' (flagged)' if c['flagged'] else ''}" for c in result["latest_month_components"][:5])
    return result.get("note") or json.dumps(result, default=str)[:300]


# ---------------------------------------------------------------- nodes
def start(state: InvestigationState) -> InvestigationState:
    cid = state["cluster_id"]
    c = q.get_cluster(cid)
    if c is None:
        raise ValueError(f"unknown cluster {cid}")
    alert = _plain({k: c.get(k) for k in (
        "cluster_id", "make", "model", "min_model_year", "max_model_year", "size", "top_component", "keywords",
        "n_crash", "n_fire", "n_injured", "n_deaths", "status", "first_spike_month", "last_spike_month",
        "matched_campno")})
    m = q.cluster_monthly(cid).tail(12)
    alert["complaints_by_month_last_12"] = {str(k.date()): int(v) for k, v in zip(m.month, m.n)}
    # The alert's own most typical complaints: they tell the planner what the failure actually is
    # (keywords alone are vague) and are citable evidence from the start.
    evidence = {}
    for r in q.cluster_complaints(cid, k=SEED_COMPLAINTS, harmful_extra=0).itertuples():
        evidence[f"C-{r.odino}"] = {"type": "complaint", "vehicle": f"{r.model_year} {alert['make']} {alert['model']}",
                                    "received": str(r.received_date)[:10], "component": r.primary_component,
                                    "crash": bool(r.is_crash), "fire": bool(r.is_fire), "injured": int(r.injured or 0),
                                    "deaths": int(r.deaths or 0), "selected_as": "typical complaint in this alert",
                                    "text": " ".join(str(r.narrative).split())[:600]}
    alert["typical_complaints"] = [f"{k} ({v['vehicle']}): {v['text'][:160]}" for k, v in evidence.items()]
    msg = f"investigator: {alert['min_model_year']}-{alert['max_model_year']} {alert['make']} {alert['model']}, " \
          f"{alert['size']} complaints about {alert['top_component']}, {len(evidence)} typical complaints read"
    return {"alert": alert, "evidence": evidence, "findings": {}, "history": [], "tool_calls": 0, "failures": 0,
            "tokens": 0, "started": time.time(), "attempts": 0, "trace": _trace(state, msg),
            "_log": {"agent": "investigator", "tool": "warehouse", "input": {"cluster_id": cid}, "summary": msg}}


PLAN_SYSTEM = """You are a vehicle-safety defect investigator. You investigate ONE alert by calling tools, one at a
time, until you have enough evidence for a brief an NHTSA reviewer would trust.

You get the alert's statistics and its typical complaints, so you already know what owners report.
Each turn you also get the QUESTIONS STILL OPEN for a thorough investigation, each with the tools that
answer it. Work through them, most important first: model years, severity, past recalls, bulletins or
investigations, the fleet trend. Choose "finish" only when every open question is answered or no tool can
answer it (say which), or when the remaining calls cannot change the brief.
Never repeat a call with the same arguments. Use the alert's make, model, model years and cluster_id in
tool arguments, and describe the failure the way the typical complaints do. A "component" argument must be
an NHTSA component name exactly as the alert's top_component is written (e.g. STRUCTURE, ENGINE, STEERING);
leave it out rather than invent one. If a tool returns an ERROR,
fix the arguments once or move on.

Reply with JSON only:
{"action": "call_tool" or "finish", "tool": "<tool name, or null when finishing>", "args": {<arguments>},
 "reason": "<one sentence: what you need and why this tool>"}"""


def _open_questions(history: list[dict]) -> str:
    """The investigation questions no successful tool call has answered yet."""
    done = {h["tool"] for h in history if not str(h["result"]).startswith("ERROR")}
    open_ = [f"- {text} (tools: {', '.join(sorted(names))})" for text, names in QUESTIONS if not names & done]
    return "\n".join(open_) or "none: every question has been looked into"


def _limit_reached(state: InvestigationState) -> str | None:
    if state["tool_calls"] >= config.INVESTIGATOR_MAX_TOOL_CALLS:
        return f"used all {config.INVESTIGATOR_MAX_TOOL_CALLS} tool calls"
    if state["tokens"] >= config.INVESTIGATOR_TOKEN_BUDGET:
        return f"token budget of {config.INVESTIGATOR_TOKEN_BUDGET:,} reached"
    if time.time() - state["started"] >= config.INVESTIGATOR_TIME_LIMIT_SECONDS:
        return f"time limit of {config.INVESTIGATOR_TIME_LIMIT_SECONDS} s reached"
    if state["failures"] >= MAX_FAILURES:
        return f"{MAX_FAILURES} tool calls failed in a row"
    return None


def plan(state: InvestigationState) -> InvestigationState:
    """Decide the next tool call, or that the evidence is enough. The first decision is the plan;
    every later one is a reflection on the result just returned."""
    agent = "reflect" if state["history"] else "plan"
    stop = _limit_reached(state)
    if stop:
        d = {"action": "finish", "tool": None, "args": {}, "reason": f"Stopped: {stop}."}
        return {"decision": d, "stop_reason": stop, "trace": _trace(state, f"{agent}: {d['reason']}"),
                "_log": {"agent": agent, "tool": "rules", "input": {"tool_calls": state["tool_calls"]},
                         "summary": d["reason"], "status": "stopped"}}

    steps = "\n".join(f"{h['n']}. {h['tool']}({json.dumps(h['args'], default=str)}) -> {h['result']}"
                      for h in state["history"]) or "none yet"
    user = (f"ALERT:\n{json.dumps(state['alert'], default=str)}\n\nTOOLS:\n{_catalogue()}\n\n"
            f"STEPS SO FAR:\n{steps}\n\n"
            f"QUESTIONS STILL OPEN:\n{_open_questions(state['history'])}\n\n"
            f"Tool calls left: {config.INVESTIGATOR_MAX_TOOL_CALLS - state['tool_calls']}.")
    if state.get("feedback"):
        user += (f"\n\nTHE VERIFIER REJECTED CLAIMS IN YOUR LAST BRIEF:\n{state['feedback']}\n"
                 "Find evidence that settles them, or finish so the writer can drop them.")
    try:
        d = llm.chat_json(PLAN_SYSTEM, user, temperature=0.2, role="plan")
    except llm.LLMUnavailable as e:
        d = {"action": "finish", "tool": None, "args": {}, "reason": f"Stopped: no LLM available ({e})."}
        return {"decision": d, "stop_reason": "LLM unavailable", "trace": _trace(state, f"{agent}: {d['reason']}"),
                "_log": {"agent": agent, "tool": "none", "summary": d["reason"], "status": "error"}}

    action = str(d.get("action", "")).lower()
    tool, args = d.get("tool"), d.get("args") if isinstance(d.get("args"), dict) else {}
    reason = str(d.get("reason") or "").strip()[:300]
    status = "ok"
    if action == "call_tool" and tool not in tools.TOOLS:
        # an unknown tool counts as a failed call, so a confused planner still stops
        reason = f"Asked for unknown tool '{tool}'. {reason}"
        action, status = "call_tool", "bad_input"
    elif action != "call_tool":
        action, tool, args = "finish", None, {}
    d = {"action": action, "tool": tool, "args": args, "reason": reason}
    summary = (f"call {tool}: {reason}" if action == "call_tool" else f"finish: {reason}")
    return {"decision": d, "stop_reason": None if action == "call_tool" else "planner judged the evidence sufficient",
            "trace": _trace(state, f"{agent}: {summary}"),
            "_log": {"agent": agent, "tool": llm.last_model(),
                     "input": {"next": tool or "finish", **args}, "summary": summary, "status": status}}


def act(state: InvestigationState) -> InvestigationState:
    """Run the tool the planner chose. call_tool logs the call itself, under the current run."""
    d = state["decision"]
    name, args = d["tool"], d.get("args") or {}
    key = json.dumps([name, args], sort_keys=True, default=str)
    if name not in tools.TOOLS:
        result = {"error": f"unknown tool {name}; available: {', '.join(tools.TOOLS)}"}
        runlog.log_step(state["run_id"], "tool", tool=str(name), input=args, output_summary=result["error"],
                        status="bad_input", error=result["error"])
    elif any(h["key"] == key for h in state["history"]):
        result = {"error": "already called with these arguments; use the earlier result or try something else"}
        runlog.log_step(state["run_id"], "tool", tool=name, input=args, output_summary="repeat call skipped",
                        status="duplicate")
    else:
        token = runlog.CURRENT_RUN.set(state["run_id"])
        try:
            result = tools.call_tool(name, args)
        finally:
            runlog.CURRENT_RUN.reset(token)
    evidence, findings = _absorb(str(name), result, state["evidence"], state["findings"])
    digest = _digest(str(name), result)
    history = state["history"] + [{"n": len(state["history"]) + 1, "tool": name, "args": args,
                                   "reason": d.get("reason"), "key": key, "result": digest}]
    return {"evidence": evidence, "findings": findings, "history": history,
            "tool_calls": state["tool_calls"] + 1,
            "failures": state["failures"] + 1 if "error" in result else 0,
            "trace": _trace(state, f"tool {name}: {digest[:160]}")}


WRITE_SYSTEM = """You are a vehicle-safety analyst writing an early-warning defect brief for NHTSA-style reviewers,
from the evidence an investigation gathered. Use ONLY that evidence. Every claim must cite one or more
evidence IDs exactly as given (C- complaint, R- recall, T- bulletin, I- investigation). Do not invent IDs,
numbers or facts. Alert statistics and tool findings may be stated without citation.
Return JSON with keys:
  title (string, <= 12 words),
  risk_level ("HIGH" | "MEDIUM" | "LOW"),
  summary (2-3 sentences),
  component (the failing part, in plain words),
  affected_model_years (list of years; use the elevated years from the findings if there are any,
                        otherwise the alert's year range),
  severity ({"crashes": int, "fires": int, "injured": int, "deaths": int}, from the findings or the alert),
  claims (list of {"text": string, "citations": [ids]}; 4-7 claims covering the failure mode, conditions or
          mileage, the safety consequence, and any similar recall, bulletin or investigation found),
  recommended_action (string)."""


def write(state: InvestigationState) -> InvestigationState:
    attempts = state.get("attempts", 0) + 1
    ev = {k: {**v, "text": str(v.get("text", ""))[:EVIDENCE_TEXT_CHARS]} for k, v in state["evidence"].items()}
    user = (f"ALERT (may be stated without citation):\n{json.dumps(state['alert'], default=str)}\n\n"
            f"TOOL FINDINGS (may be stated without citation):\n{json.dumps(state['findings'], default=str)}\n\n"
            f"EVIDENCE:\n{json.dumps(ev, default=str, indent=1)}")
    if state.get("feedback"):
        user += f"\n\nYOUR PREVIOUS DRAFT WAS REJECTED BY THE VERIFIER:\n{state['feedback']}\n" \
                "Reword those claims so the cited evidence supports them, or drop them."
    try:
        draft = llm.chat_json(WRITE_SYSTEM, user, role="draft")
        used = llm.last_model()
    except llm.LLMUnavailable as e:
        log.warning("writer fell back to the template: %s", e)
        draft, used = _template_draft(state["alert"], state["evidence"]), "template (LLM unavailable)"
    msg = f"writer: attempt {attempts} produced {len(draft.get('claims', []))} claims from {len(ev)} records"
    return {"draft": draft, "attempts": attempts, "draft_model": used, "trace": _trace(state, msg),
            "_log": {"agent": "writer", "tool": used,
                     "input": {"attempt": attempts, "evidence_items": len(ev), "has_feedback": bool(state.get("feedback"))},
                     "summary": msg}}


def verify(state: InvestigationState) -> InvestigationState:
    out = verifier_agent(state)
    claims = out["verification"]["claims"]
    rejected = sum(c["verdict"] == "rejected" for c in claims)
    status = "ok"
    if rejected or out["verification"].get("summary", {}).get("verdict") == "rejected":
        status = "retry" if route_after_verify({**state, **out}) == "retry" else "rejected_claims"
    return {**out, "_log": {"agent": "verifier_agent", "tool": None, "input": {"claims": len(claims)},
                            "summary": out["trace"][-1], "status": status}}


def publish(state: InvestigationState) -> InvestigationState:
    d, v, a = state["draft"], state["verification"], state["alert"]
    verified = [x for x in v["claims"] if x["verdict"] == "verified"]
    summary, summary_replaced = final_summary(d, v)     # never publish an unverified summary
    brief = {
        "run_id": state["run_id"], "agent": "investigator", "cluster_id": state["cluster_id"],
        "vehicle": f"{a['min_model_year']}-{a['max_model_year']} {a['make']} {a['model']}", "status": a["status"],
        "title": d.get("title"), "risk_level": d.get("risk_level"), "summary": summary,
        "summary_replaced": summary_replaced,
        "component": d.get("component"), "affected_model_years": d.get("affected_model_years"),
        "severity": d.get("severity"),
        "claims": [{"text": x["text"], "citations": x["citations"]} for x in verified],
        "rejected_claims": [{"text": x["text"], "reason": x["reason"]} for x in v["claims"] if x["verdict"] == "rejected"],
        "recommended_action": d.get("recommended_action"),
        "evidence": state["evidence"], "findings": state["findings"],
        "investigation": [{k: h[k] for k in ("n", "tool", "args", "reason", "result")} for h in state["history"]],
        "tool_calls": state["tool_calls"], "stop_reason": state.get("stop_reason"),
        "citation_coverage": 1.0 if verified else 0.0,
        "generated_by": state.get("draft_model") or llm.model_name("draft"),
        "planned_by": llm.model_name("plan"),
        "verified_by": llm.model_name("verify") if llm.active_provider() != "offline" else "rules",
        "attempts": state.get("attempts"), "tokens": state.get("tokens"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trace": state.get("trace", []) + ["publish: brief saved"],
    }
    q.save_brief(state["cluster_id"], brief)
    return {"brief": brief, "_log": {"agent": "publish", "tool": "warehouse",
                                     "summary": f"brief saved with {len(verified)} verified claims"}}


# ---------------------------------------------------------------- logging + graph
def _logged(name: str, fn):
    """Run a node and record it as one row in ML.AGENT_RUNS (tokens, time, outcome), and keep a
    running token total for the budget. Nodes describe their step in a private "_log" entry."""
    @functools.wraps(fn)
    def run(state: InvestigationState) -> InvestigationState:
        llm.take_usage()
        t0 = time.perf_counter()
        try:
            out = fn(state)
        except Exception as e:
            tin, tout = llm.take_usage()
            runlog.log_step(state.get("run_id", "unlogged"), name, input={"cluster_id": state.get("cluster_id")},
                            tokens_in=tin, tokens_out=tout, seconds=time.perf_counter() - t0,
                            status="error", error=repr(e))
            raise
        tin, tout = llm.take_usage()
        meta = out.pop("_log", {})
        tool = meta.get("tool")
        if tool is None:
            tool = llm.last_model() if tin else "rules"
        runlog.log_step(state["run_id"], meta.get("agent", name), tool=tool, input=meta.get("input", {}),
                        output_summary=meta.get("summary", ""), tokens_in=tin, tokens_out=tout,
                        seconds=time.perf_counter() - t0, status=meta.get("status", "ok"))
        out["tokens"] = (out.get("tokens") or state.get("tokens", 0)) + tin + tout
        return out
    return run


def _after_plan(state: InvestigationState) -> str:
    return "act" if state["decision"]["action"] == "call_tool" else "write"


def build_graph():
    g = StateGraph(InvestigationState)
    g.add_node("start", _logged("investigator", start))
    g.add_node("plan", _logged("plan", plan))
    g.add_node("act", act)                    # tool calls log themselves
    g.add_node("write", _logged("writer", write))
    g.add_node("verify", _logged("verifier_agent", verify))
    g.add_node("publish", _logged("publish", publish))
    g.set_entry_point("start")
    g.add_edge("start", "plan")
    g.add_conditional_edges("plan", _after_plan, {"act": "act", "write": "write"})
    g.add_edge("act", "plan")
    g.add_edge("write", "verify")
    g.add_conditional_edges("verify", route_after_verify, {"retry": "write", "publish": "publish"})
    g.add_edge("publish", END)
    return g.compile()


_GRAPH = None


def investigate(cluster_id: str) -> dict:
    """Investigate one alert and return the published brief (also saved to ML.BRIEFS and ML.BRIEF_RUNS)."""
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    state = {"cluster_id": cluster_id, "run_id": runlog.new_run_id("investigate")}
    return _GRAPH.invoke(state, {"recursion_limit": 100})["brief"]


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    b = investigate(sys.argv[1] if len(sys.argv) > 1 else "TOYOTA__TACOMA__001")
    print(json.dumps({k: b[k] for k in ("run_id", "title", "risk_level", "tool_calls", "stop_reason", "tokens",
                                        "affected_model_years", "severity", "claims", "rejected_claims")},
                     indent=2, default=str))
