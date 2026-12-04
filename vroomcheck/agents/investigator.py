"""Defect Investigator: an agent that decides for itself how to investigate an alert.

The brief pipeline in graph.py always runs the same four steps. The Investigator instead plans: it
looks at the alert, picks one of the seven tools in tools.py, reads the result, and decides again
(reflects) until it has enough evidence or hits a limit. Then it writes a cited brief that the
verifier checks claim by claim.

    start ─► plan ─► act ─► reflect ─► act ─► ... ─► write ─► verify ─► publish
                       ▲                                ▲         │
                       └──── replan ◄── revise ◄────────┼─────────┘  too many claims (or the summary) rejected
                             (up to 2 tool calls to find │
                              evidence for them)  ───────┘

When the verifier rejects claims, they go back to the planner with the verifier's reasons. It may call
a couple more tools to find evidence that settles them, then the writer redrafts: it rewords or drops
the rejected claims and keeps the verified ones. At most INVESTIGATOR_MAX_DRAFTS drafts.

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
from vroomcheck.agents.graph import (MAX_REJECT_RATE, _template_draft, final_summary, safe_action, tidy_title,
                                    verifier_agent)
from vroomcheck.services import queries as q

log = logging.getLogger(__name__)
MAX_FAILURES = 3            # failed tool calls in a row before the investigation stops
SEED_COMPLAINTS = 3        # typical complaints read at the start, so the planner knows the failure
# What a thorough investigation establishes, and the tools that can answer each question.
QUESTIONS = [
    ("which model years are affected", {"affected_model_years"}),
    ("how severe it is (crashes, fires, injuries, deaths)", {"harm_counts"}),
    ("whether this vehicle already has a recall for this failure", {"vehicle_recalls"}),
    ("whether similar defects were recalled before, by any manufacturer", {"similar_recalls"}),
    ("whether the manufacturer issued service bulletins about it", {"related_tsbs"}),
    ("whether NHTSA opened an investigation on this vehicle (and whether it is still open)",
     {"related_investigations"}),
    ("whether this vehicle's complaint share for the component is rising against the fleet", {"p_score_history"}),
    ("what else owners report beyond the typical complaints (conditions, mileage, model years)",
     {"search_complaints"}),
]
# The call the guardrail makes for a question the planner tried to skip (first tool of the question).
_GUARDRAIL_TOOL = {"which model years": "affected_model_years", "how severe": "harm_counts",
                   "whether similar": "similar_recalls", "whether this vehicle already": "vehicle_recalls", "whether the manufacturer": "related_tsbs",
                   "whether NHTSA": "related_investigations",
                   "whether this vehicle": "p_score_history", "what else owners": "search_complaints"}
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
    revision: int                   # revision round (0 = first draft)
    revision_calls_left: int        # tool calls the planner may still make in this revision
    to_settle: str                  # rejected claims, with citations and reasons, for the planner and writer
    guidance: str                   # a note from whoever asked for the investigation (Supervisor or reviewer)
    hide_recall: bool               # evaluation: don't show the planner which recall matched this alert
    requested_by: str               # the Supervisor run (or review) that asked for it, if any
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
    if not lists and name in ("affected_model_years", "harm_counts", "p_score_history", "vehicle_recalls"):
        r = dict(result)
        if name == "p_score_history" and "months" in r:
            r["months"] = r["months"][-12:]
        findings[name] = r
        fid, text = _finding_record(name, r)
        evidence[fid] = {"type": "finding", "tool": name, "text": text}
    return evidence, findings


def _finding_record(name: str, r: dict) -> tuple[str, str]:
    """A citable ID and a plain statement of a numeric tool result, so the numbers in a brief can be
    cited and checked like any complaint or recall."""
    if name == "vehicle_recalls":             # no recall on this vehicle matched: that is itself evidence
        return "F-VEHICLE-RECALLS", f"Recalls already issued for this vehicle: {r.get('note', 'none found')}."
    if name == "affected_model_years":
        years = "; ".join(f"MY{y['model_year']}: {y['complaints']} complaints vs {y['expected_if_even']} expected "
                          f"if spread evenly (p={y['p_value']}){' ELEVATED' if y['elevated'] else ''}"
                          for y in r.get("years", []) if y.get("complaints"))
        return "F-MODEL-YEARS", (f"Binomial model-year test for {r.get('cluster_id')}: elevated years "
                                 f"{r.get('elevated_years') or 'none'}. {years}")
    if name == "harm_counts":
        return "F-HARM", (f"Harm in {r['scope']}: {r['complaints']} complaints, {r['crashes']} crashes, "
                          f"{r['fires']} fires, {r['injured']} injured, {r['deaths']} deaths. "
                          f"Example complaints: {', '.join(r.get('example_ids', [])) or 'none'}.")
    comp = r.get("component")
    if comp:
        months = "; ".join(f"{m['month'][:7]}: {m['complaints']} complaints, share {m['share']} vs fleet "
                           f"{m['fleet_share']}, P={m['p']}{' FLAGGED' if m['flagged'] else ''}" for m in r["months"])
        events = "; ".join(f"{e['start'][:7]} to {e['end'][:7]} ({e['flagged_months']} flagged months)"
                           for e in r.get("events", [])) or "none"
        return f"F-TREND-{comp.replace(' ', '-').replace('/', '-')}", (
            f"ESV26-289 fleet comparison for {r['vehicle']} {comp}, by month: {months}. Flagged events: {events}.")
    top = "; ".join(f"{c['component']}: P={c['p']}{' FLAGGED' if c['flagged'] else ''}, "
                    f"{c['complaints_12m']} complaints in 12 months" for c in r.get("latest_month_components", []))
    return "F-TREND", f"ESV26-289 fleet comparison for {r.get('vehicle')}, latest month, by component: {top}."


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
    if result.get("recalls") and name == "vehicle_recalls":
        # every candidate, with its consequence: the matching recall often ranks 4th-7th, and its consequence
        # ("can cause an engine stall") is what matches the owners' symptoms, not its cause
        return f"{len(result['recalls'])} recalls on this vehicle (best wording match first): " + "; ".join(
            f"{r['id']} ({r['date']}, MY{r['model_years'][0]}-{r['model_years'][-1]}"
            f"{', similarity ' + str(r['similarity']) if 'similarity' in r else ''}): {r['defect'][:70]} "
            f"Consequence: {(r.get('consequence') or '')[:60]}"
            for r in result["recalls"])
    if result.get("recalls"):
        return f"{len(result['recalls'])} recalls: " + "; ".join(
            f"{r['id']} (similarity {r.get('similarity')}, {r['makes']}): {r['defect'][:80]}" for r in result["recalls"][:4])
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
    if state.get("hide_recall"):        # the evaluation measures whether the Investigator finds it itself
        alert.pop("matched_campno", None)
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
    by_month = "; ".join(f"{k[:7]}: {v}" for k, v in alert["complaints_by_month_last_12"].items())
    evidence["A-ALERT"] = {"type": "alert_statistics", "text": (
        f"Vroomcheck alert {cid}: {alert['size']} complaints about {alert['top_component']} on "
        f"{alert['min_model_year']}-{alert['max_model_year']} {alert['make']} {alert['model']}; "
        f"{alert['n_crash']} crashes, {alert['n_fire']} fires, {alert['n_injured']} injured, {alert['n_deaths']} deaths; "
        f"status {alert['status']}; spike from {str(alert['first_spike_month'])[:7]} to "
        f"{str(alert['last_spike_month'])[:7]}. "
        f"Complaints by month: {by_month}.")}
    msg = f"investigator: {alert['min_model_year']}-{alert['max_model_year']} {alert['make']} {alert['model']}, " \
          f"{alert['size']} complaints about {alert['top_component']}, {len(evidence) - 1} typical complaints read"
    return {"alert": alert, "evidence": evidence, "findings": {}, "history": [], "tool_calls": 0, "failures": 0,
            "tokens": 0, "started": time.time(), "attempts": 0, "trace": _trace(state, msg),
            "_log": {"agent": "investigator", "tool": "warehouse", "summary": msg,
                     "input": {"cluster_id": cid,
                               **{k: state[k] for k in ("requested_by", "guidance") if state.get(k)}}}}


PLAN_SYSTEM = """You are a vehicle-safety defect investigator. You investigate ONE alert by calling tools, one at a
time, until you have enough evidence for a brief an NHTSA reviewer would trust.

You get the alert's statistics and its typical complaints, so you already know what owners report.
Each turn you also get the QUESTIONS STILL OPEN for a thorough investigation, each with the tools that
answer it. Work through them, most important first: model years, severity, this vehicle's own recalls,
similar recalls from other makers, NHTSA investigations, service bulletins, the fleet trend. For
vehicle_recalls, describe the failure the way the typical complaints do. Its candidates are ranked by wording,
and owners describe symptoms ("stalls, loses power") while a recall often names the internal cause ("connecting
rod bearings may wear"): read each candidate's consequence and model years, since a lower-ranked one may be the
match. If an NHTSA investigation names a recall, check for it with vehicle_recalls. Choose "finish" only when every open question is answered or no tool can
answer it (say which), or when the remaining calls cannot change the brief.
Never repeat a call with the same arguments. Use the alert's make, model, model years and cluster_id in
tool arguments, and describe the failure the way the typical complaints do. A "component" argument must be
an NHTSA component name exactly as the alert's top_component is written (e.g. STRUCTURE, ENGINE, STEERING);
leave it out rather than invent one. If a tool returns an ERROR,
fix the arguments once or move on.

Reply with JSON only:
{"action": "call_tool" or "finish", "tool": "<tool name, or null when finishing>", "args": {<arguments>},
 "reason": "<one sentence: what you need and why this tool>"}"""


def _open_list(history: list[dict]) -> list[str]:
    """The investigation questions no tool call has been tried for yet (a failed call counts as tried)."""
    tried = {h["tool"] for h in history}
    return [f"- {text} (tools: {', '.join(sorted(names))})" for text, names in QUESTIONS if not names & tried]


def _guardrail_call(history: list[dict], alert: dict) -> tuple[str, str, dict] | None:
    """The first untried question, and a standard call that answers it from the alert's own details."""
    tried = {h["tool"] for h in history}
    for text, names in QUESTIONS:
        if names & tried:
            continue
        tool = next(v for k, v in _GUARDRAIL_TOOL.items() if text.startswith(k))
        cid, mk, md = alert["cluster_id"], alert["make"], alert["model"]
        y0, y1 = int(alert["min_model_year"]), int(alert["max_model_year"])
        args = {"affected_model_years": {"cluster_id": cid}, "harm_counts": {"cluster_id": cid},
                "similar_recalls": {"cluster_id": cid},
                "related_investigations": {"make": mk, "model": md, "year_from": y0, "year_to": y1},
                "vehicle_recalls": {"make": mk, "model": md, "year_from": y0, "year_to": y1,
                                    "query": str(alert.get("keywords") or alert["top_component"])},
                "related_tsbs": {"make": mk, "model": md, "year_from": y0, "year_to": y1,
                                 "query": str(alert.get("keywords") or alert["top_component"])},
                "p_score_history": {"make": mk, "model": md, "component": alert["top_component"]},
                "search_complaints": {"query": str(alert.get("keywords") or alert["top_component"]),
                                      "make": mk, "model": md}}[tool]
        return text, tool, args
    return None


def _open_questions(history: list[dict]) -> str:
    return "\n".join(_open_list(history)) or "none: every question has been looked into"


def _limit_reached(state: InvestigationState) -> str | None:
    if state.get("revision"):
        if state.get("revision_calls_left", 0) <= 0:
            return f"used the {config.INVESTIGATOR_REVISION_TOOL_CALLS} tool calls allowed for a revision"
    elif state["tool_calls"] >= config.INVESTIGATOR_MAX_TOOL_CALLS:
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
    revising = bool(state.get("revision"))
    agent = "replan" if revising else ("reflect" if state["history"] else "plan")
    stop = _limit_reached(state)
    if stop:
        d = {"action": "finish", "tool": None, "args": {}, "reason": f"Stopped: {stop}."}
        return {"decision": d, "stop_reason": stop, "trace": _trace(state, f"{agent}: {d['reason']}"),
                "_log": {"agent": agent, "tool": "rules", "input": {"tool_calls": state["tool_calls"]},
                         "summary": d["reason"], "status": "stopped"}}

    steps = "\n".join(f"{h['n']}. {h['tool']}({json.dumps(h['args'], default=str)}) -> {h['result']}"
                      for h in state["history"]) or "none yet"
    user = f"ALERT:\n{json.dumps(state['alert'], default=str)}\n\n"
    if state.get("guidance"):
        user += f"NOTE FROM WHOEVER ASKED FOR THIS INVESTIGATION (take it into account):\n{state['guidance']}\n\n"
    user += f"TOOLS:\n{_catalogue()}\n\nSTEPS SO FAR:\n{steps}\n\n"
    if revising:
        user += (f"THE VERIFIER REJECTED THESE CLAIMS IN THE BRIEF (claim, what it cited, why):\n"
                 f"{state.get('to_settle')}\n\n"
                 "Call a tool only if it can find evidence that would correctly support or correct one of them, "
                 "for example a recall that really is about this failure, or the actual dates of an investigation. "
                 "Otherwise finish: the writer will reword or drop them.\n"
                 f"Tool calls left for this revision: {state.get('revision_calls_left', 0)}.")
    else:
        user += (f"QUESTIONS STILL OPEN:\n{_open_questions(state['history'])}\n\n"
                 f"Tool calls left: {config.INVESTIGATOR_MAX_TOOL_CALLS - state['tool_calls']}.")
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
    guard = _guardrail_call(state["history"], state["alert"]) if action == "finish" and not revising else None
    if guard and state["tool_calls"] < config.INVESTIGATOR_MIN_TOOL_CALLS:
        # The planner wanted to stop before trying the basic checks (in testing it claimed "all questions
        # addressed" without calling a tool). The guardrail runs the next untried check instead.
        question, tool, args = guard
        action, status = "call_tool", "guardrail"
        reason = (f"Guardrail: the planner tried to stop after {state['tool_calls']} tool call(s) without checking "
                  f"{question}, so {tool} runs next. The planner said: {reason}")[:400]
        d = {"action": action, "tool": tool, "args": args, "reason": reason}
    summary = (f"call {tool}: {reason}" if action == "call_tool" else f"finish: {reason}")
    done = "planner judged the evidence sufficient" if not revising else state.get("stop_reason")
    return {"decision": d, "stop_reason": None if action == "call_tool" else done,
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
    left = {"revision_calls_left": state.get("revision_calls_left", 0) - 1} if state.get("revision") else {}
    return {"evidence": evidence, "findings": findings, "history": history, **left,
            "tool_calls": state["tool_calls"] + 1,
            "failures": state["failures"] + 1 if "error" in result else 0,
            "trace": _trace(state, f"tool {name}: {digest[:160]}")}


WRITE_SYSTEM = """You are a vehicle-safety analyst writing an early-warning defect brief for NHTSA-style reviewers,
from the evidence an investigation gathered. Use ONLY that evidence. Every claim must cite one or more
evidence ID listed under EVIDENCE, exactly as given: C- complaint, R- recall, T- bulletin, I- investigation,
A-ALERT for the alert's own statistics and F- for a tool finding (model years, harm counts, fleet trend).
Numbers must come from those records and cite them. Never cite anything else, and do not invent IDs,
numbers or facts.
Cite a recall, bulletin or investigation only if it is about the same failure as the alert (or a closely
similar failure mode); leave records about other parts, symptoms or vehicles out of the brief.
A recall on THIS vehicle covers the failure when its consequence matches what owners report and its model
years overlap the complaints, even if it names an internal cause owners never mention (a recall for worn
connecting rod bearings "can cause an engine stall" covers complaints that the engine stalls); it need not be
the first candidate listed. Don't claim a recall covers the failure when its consequence describes something else.
If a recall on THIS vehicle covers the same failure, say so plainly in the summary and a claim (with its date
and model years), and make the recommended action about that recall: whether its remedy covers these
complaints and model years, and whether repaired vehicles still fail. If F-VEHICLE-RECALLS says no recall on
this vehicle matches, you may state that no recall covers the failure yet, citing it.
Name the failure the way the complaints describe it, in the title, the summary and the claims. The NHTSA
component label is only how owners filed their complaints, and it can be wrong (sudden acceleration filed under
"Forward Collision Avoidance"): keep it out of the title unless it matches what owners describe, and if it
differs, mention it once as "filed under <label>".
Return JSON with keys:
  title (string, <= 12 words: the vehicle and the failure owners describe, not the NHTSA component label),
  risk_level ("HIGH" | "MEDIUM" | "LOW"),
  summary (2-3 sentences),
  component (the failing part, in plain words),
  affected_model_years (list of years; use the elevated years from the findings if there are any,
                        otherwise the alert's year range),
  severity ({"crashes": int, "fires": int, "injured": int, "deaths": int}, from the findings or the alert),
  claims (list of {"text": string, "citations": [ids]}; 4-7 claims covering the failure mode, conditions or
          mileage, the safety consequence, and any similar recall, bulletin or investigation found),
  recommended_action (string: the next step for a safety regulator or the manufacturer's safety team,
          e.g. open a preliminary evaluation, request field reports and warranty data from the manufacturer,
          check whether an existing recall on THIS vehicle covers it, or keep monitoring for crashes. A recall
          from another manufacturer or on another vehicle is a precedent, never a remedy: only a recall on this
          same vehicle can cover these complaints. Don't order a recall, suspend sales or tell owners to stop
          driving; those are decisions for the regulator after an investigation. Never tell owners to disable,
          switch off or bypass a safety system, and never give mechanical or driving advice)."""


def write(state: InvestigationState) -> InvestigationState:
    attempts = state.get("attempts", 0) + 1
    # documents are trimmed; statistics (A-, F-) are kept whole, since their numbers are what gets cited
    ev = {k: {**v, "text": str(v.get("text", ""))[:EVIDENCE_TEXT_CHARS if k[:2] not in ("A-", "F-") else 1500]}
          for k, v in state["evidence"].items()}
    user = f"EVIDENCE:\n{json.dumps(ev, default=str, indent=1)}"
    if str(state.get("requested_by", "")).startswith("review"):
        # a reviewer sent the last brief back: the writer must see the objection as well as the planner
        user += f"\n\nA REVIEWER SENT THE PREVIOUS BRIEF BACK; ADDRESS THEIR COMMENT:\n{state['guidance']}"
    if state.get("to_settle"):
        kept = [{"text": c["text"], "citations": c["citations"]}
                for c in state["verification"]["claims"] if c["verdict"] == "verified"]
        user += (f"\n\nTHE VERIFIER REJECTED THESE PARTS OF YOUR LAST DRAFT (claim, what it cited, why):\n"
                 f"{state['to_settle']}\n"
                 "Rewrite each so its citations really support it (new evidence may have been added above), "
                 "or drop it. Write the summary only from claims the evidence supports.\n"
                 f"KEEP THESE VERIFIED CLAIMS (you may reword them slightly):\n{json.dumps(kept)}")
    try:
        draft = llm.chat_json(WRITE_SYSTEM, user, role="draft")
        used = llm.last_model()
    except llm.LLMUnavailable as e:
        log.warning("writer fell back to the template: %s", e)
        draft, used = _template_draft(state["alert"], state["evidence"]), "template (LLM unavailable)"
    msg = f"writer: attempt {attempts} produced {len(draft.get('claims', []))} claims from {len(ev)} records"
    return {"draft": draft, "attempts": attempts, "draft_model": used, "trace": _trace(state, msg),
            "_log": {"agent": "writer", "tool": used,
                     "input": {"attempt": attempts, "evidence_items": len(ev), "has_feedback": bool(state.get("to_settle"))},
                     "summary": msg}}


def verify(state: InvestigationState) -> InvestigationState:
    out = verifier_agent(state)
    claims = out["verification"]["claims"]
    rejected = sum(c["verdict"] == "rejected" for c in claims)
    status = "ok"
    if rejected or out["verification"].get("summary", {}).get("verdict") == "rejected":
        status = "retry" if _after_verify({**state, **out}) == "revise" else "rejected_claims"
    return {**out, "_log": {"agent": "verifier_agent", "tool": None, "input": {"claims": len(claims)},
                            "summary": out["trace"][-1], "status": status}}


def _after_verify(state: InvestigationState) -> str:
    """Revise when too many claims (or the summary) were rejected and drafts and tokens remain."""
    v = state["verification"]
    needs = v["reject_rate"] > MAX_REJECT_RATE or v.get("summary", {}).get("verdict") == "rejected"
    if (needs and state.get("attempts", 0) < config.INVESTIGATOR_MAX_DRAFTS
            and state.get("tokens", 0) < config.INVESTIGATOR_TOKEN_BUDGET):
        return "revise"
    return "publish"


def revise(state: InvestigationState) -> InvestigationState:
    """Send the rejected claims back to the planner, with what they cited and why they failed."""
    v, d = state["verification"], state["draft"]
    rejected = [c for c in v["claims"] if c["verdict"] == "rejected"]
    lines = [f'- "{c["text"]}" (cited {", ".join(c.get("citations") or []) or "nothing"}): {c["reason"]}'
             for c in rejected]
    if v.get("summary", {}).get("verdict") == "rejected":
        lines.append(f'- the summary "{d.get("summary", "")}": {v["summary"]["reason"]}')
    rnd = state.get("revision", 0) + 1
    msg = (f"revise: round {rnd}, {len(rejected)} rejected claim(s)"
           f"{' and the summary' if v.get('summary', {}).get('verdict') == 'rejected' else ''} sent back to the planner")
    return {"to_settle": "\n".join(lines), "revision": rnd, "failures": 0,
            "revision_calls_left": config.INVESTIGATOR_REVISION_TOOL_CALLS, "trace": _trace(state, msg),
            "_log": {"agent": "revise", "tool": "rules", "input": {"round": rnd, "rejected_claims": len(rejected)},
                     "summary": msg + ": " + " | ".join(c["reason"][:120] for c in rejected)}}


def publish(state: InvestigationState) -> InvestigationState:
    d, v, a = state["draft"], state["verification"], state["alert"]
    verified = [x for x in v["claims"] if x["verdict"] == "verified"]
    summary, summary_replaced = final_summary(d, v)     # never publish an unverified summary
    brief = {
        "run_id": state["run_id"], "agent": "investigator", "cluster_id": state["cluster_id"],
        "vehicle": f"{a['min_model_year']}-{a['max_model_year']} {a['make']} {a['model']}", "status": a["status"],
        "title": tidy_title(d.get("title")), "risk_level": d.get("risk_level"), "summary": summary,
        "summary_replaced": summary_replaced,
        "component": d.get("component"), "affected_model_years": d.get("affected_model_years"),
        "severity": d.get("severity"),
        "claims": [{"text": x["text"], "citations": x["citations"]} for x in verified],
        "rejected_claims": [{"text": x["text"], "reason": x["reason"]} for x in v["claims"] if x["verdict"] == "rejected"],
        **dict(zip(("recommended_action", "recommended_action_replaced"), safe_action(d.get("recommended_action")))),
        "evidence": state["evidence"], "findings": state["findings"],
        "investigation": [{k: h[k] for k in ("n", "tool", "args", "reason", "result")} for h in state["history"]],
        "tool_calls": state["tool_calls"], "stop_reason": state.get("stop_reason"),
        "citation_coverage": 1.0 if verified else 0.0,
        "generated_by": state.get("draft_model") or llm.model_name("draft"),
        "planned_by": llm.model_name("plan"),
        "verified_by": llm.model_name("verify") if llm.active_provider() != "offline" else "rules",
        "attempts": state.get("attempts"), "revisions": state.get("revision", 0), "tokens": state.get("tokens"),
        "guidance": state.get("guidance"), "requested_by": state.get("requested_by"),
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
    g.add_node("revise", _logged("revise", revise))
    g.add_node("publish", _logged("publish", publish))
    g.set_entry_point("start")
    g.add_edge("start", "plan")
    g.add_conditional_edges("plan", _after_plan, {"act": "act", "write": "write"})
    g.add_edge("act", "plan")
    g.add_edge("write", "verify")
    g.add_conditional_edges("verify", _after_verify, {"revise": "revise", "publish": "publish"})
    g.add_edge("revise", "plan")              # the planner may gather evidence for the rejected claims
    g.add_edge("publish", END)
    return g.compile()


_GRAPH = None


def investigate(cluster_id: str, guidance: str | None = None, requested_by: str | None = None,
                hide_recall: bool = False) -> dict:
    """Investigate one alert and return the published brief (also saved to ML.BRIEFS and ML.BRIEF_RUNS).
    guidance is a note for the planner, from the Supervisor or a reviewer who sent a brief back."""
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    state = {"cluster_id": cluster_id, "run_id": runlog.new_run_id("investigate"),
             **({"guidance": guidance} if guidance else {}), **({"requested_by": requested_by} if requested_by else {}),
             **({"hide_recall": True} if hide_recall else {})}
    return _GRAPH.invoke(state, {"recursion_limit": 100})["brief"]


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    b = investigate(sys.argv[1] if len(sys.argv) > 1 else "TOYOTA__TACOMA__001")
    print(json.dumps({k: b[k] for k in ("run_id", "title", "risk_level", "tool_calls", "stop_reason", "tokens",
                                        "affected_model_years", "severity", "claims", "rejected_claims")},
                     indent=2, default=str))
