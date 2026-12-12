"""Supervisor agent: decides which alerts to investigate first, briefs the Investigator, and sends the
results to the Review queue.

    rank ─► triage ─► dispatch ─► dispatch ─► ... ─► report

* rank      fixed rules, so a serious alert can never be skipped: a safety tier first (deaths, fires or
            several injuries or crashes come before everything else), then the alert's priority score
            (complaint volume × spike strength × harm rate × component severity). Alerts with a brief
            from the last SUPERVISOR_FRESH_DAYS days are skipped. SUPERVISOR_DAILY_INVESTIGATIONS can cap
            investigations per day (0, the default, means no cap).
* triage    the LLM writes, for each chosen alert, why it matters now and what the Investigator should
            pay most attention to. That note is handed to the Investigator's planner as guidance.
* dispatch  runs the Investigator on one alert. Its brief lands in ML.BRIEF_RUNS, so the Review queue
            shows it, waiting for an analyst.
* report    a summary of what was investigated, skipped and why.

Every step is logged to ML.AGENT_RUNS under a run ID like supervise-20261204T150000-1a2b3c, and each
investigation records which Supervisor run asked for it.

    python -m vroomcheck.agents.supervisor --dry-run     # the ranking only, no LLM and no investigations
    python -m vroomcheck.agents.supervisor --top 3
"""
from __future__ import annotations

import argparse
import functools
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from vroomcheck import config
from vroomcheck.agents import llm, runlog
from vroomcheck.services import queries as q

log = logging.getLogger(__name__)
SHOW_IN_RANKING = 10   # alerts kept in the logged ranking


# ---------------------------------------------------------------- ranking (rules, no LLM)
def safety_tier(a: dict) -> tuple[int, str]:
    """1 = people were badly hurt or a fire was reported, 2 = some harm, 3 = no harm reported yet."""
    deaths, fires = int(a.get("n_deaths") or 0), int(a.get("n_fire") or 0)
    injured, crashes = int(a.get("n_injured") or 0), int(a.get("n_crash") or 0)
    words = ((deaths, "death", "deaths"), (fires, "fire", "fires"), (injured, "injured", "injured"),
             (crashes, "crash", "crashes"))
    harm = ", ".join(f"{n} {one if n == 1 else many}" for n, one, many in words if n)
    if deaths or fires or injured >= 5 or crashes >= 5:
        return 1, harm
    if injured or crashes:
        return 2, harm
    return 3, "no crashes, fires or injuries reported"


def rank_alerts(alerts: pd.DataFrame, last_brief: dict[str, Any], now: datetime | None = None) -> list[dict]:
    """Every EMERGING alert in order: safety tier, then priority. Each says whether it is fresh."""
    now = now or datetime.now()
    fresh_after = pd.Timestamp(now - timedelta(days=config.SUPERVISOR_FRESH_DAYS))
    ranked = []
    for a in alerts.to_dict("records"):
        tier, harm = safety_tier(a)
        seen = last_brief.get(a["cluster_id"])
        fresh = seen is not None and pd.Timestamp(seen) >= fresh_after
        ranked.append({
            "cluster_id": a["cluster_id"],
            "vehicle": f"{a['min_model_year']}-{a['max_model_year']} {a['make']} {a['model']}",
            "component": a.get("top_component"), "complaints": int(a.get("size") or 0),
            "tier": tier, "harm": harm, "priority": round(float(a.get("priority") or 0), 2),
            "last_spike": str(a.get("last_spike_month"))[:7], "keywords": a.get("keywords"),
            "fresh_brief": bool(fresh),
            "last_brief": None if seen is None else pd.Timestamp(seen).strftime("%Y-%m-%d %H:%M"),
        })
    ranked.sort(key=lambda r: (r["tier"], -r["priority"]))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    return ranked


def choose(ranked: list[dict], batch: int, done_today: int) -> tuple[list[dict], str | None]:
    """The alerts to investigate now: the top ones without a fresh brief, within today's cap (if one is set)."""
    if config.SUPERVISOR_DAILY_INVESTIGATIONS <= 0:            # no daily cap
        return [r for r in ranked if not r["fresh_brief"]][:batch], None
    room = max(0, config.SUPERVISOR_DAILY_INVESTIGATIONS - done_today)
    if room == 0:
        return [], f"daily cap of {config.SUPERVISOR_DAILY_INVESTIGATIONS} investigations already reached"
    picks = [r for r in ranked if not r["fresh_brief"]][:min(batch, room)]
    note = None if room >= batch else f"only {room} investigation(s) left under today's cap"
    return picks, note


# ---------------------------------------------------------------- graph
class SupervisorState(TypedDict, total=False):
    run_id: str
    batch: int
    dry_run: bool
    ranked: list[dict]
    picks: list[dict]
    cap_note: str | None
    notes: dict[str, dict]          # cluster_id -> {"why_now", "focus"}
    results: list[dict]             # one per investigation
    report: dict
    trace: list[str]


def _trace(state: SupervisorState, msg: str) -> list[str]:
    log.info(msg)
    return state.get("trace", []) + [msg]


def rank(state: SupervisorState) -> SupervisorState:
    alerts = q.list_alerts("EMERGING", None, 500)
    ranked = rank_alerts(alerts, q.latest_brief_times())
    picks, cap_note = choose(ranked, state.get("batch", config.SUPERVISOR_BATCH), q.investigations_today())
    fresh = sum(r["fresh_brief"] for r in ranked)
    msg = (f"supervisor: ranked {len(ranked)} emerging alerts ({sum(r['tier'] == 1 for r in ranked)} in safety "
           f"tier 1); {fresh} skipped for a fresh brief; chose "
           f"{', '.join(p['cluster_id'] for p in picks) or 'none'}" + (f" ({cap_note})" if cap_note else ""))
    keep = ("rank", "cluster_id", "vehicle", "tier", "harm", "priority", "fresh_brief", "last_brief")
    return {"ranked": ranked, "picks": picks, "cap_note": cap_note, "trace": _trace(state, msg),
            "_log": {"agent": "supervisor", "tool": "rules", "summary": msg,
                     "input": {"alerts": len(ranked), "fresh_skipped": fresh, "batch": state.get("batch"),
                               "chosen": [p["cluster_id"] for p in picks],
                               "ranking": [{k: r[k] for k in keep} for r in ranked[:SHOW_IN_RANKING]]}}}


TRIAGE_SYSTEM = """You are the supervisor of a vehicle-safety defect team. For each alert chosen for
investigation, write two short sentences for the investigator, using ONLY the statistics and complaints given:
  why_now: why this alert deserves attention now (harm, size, how sharp or recent the spike is),
  focus: what the investigation should establish first about the failure owners describe
         (for example the model years, a similar past recall, or whether NHTSA is already investigating).
Each alert comes with two of its most typical complaints. Name the failure the way those complaints describe
it: the keywords and the NHTSA component label can be misleading, so when they disagree, trust the complaints.
Do not invent numbers, recalls or investigations. Reply with JSON only:
{"notes": [{"cluster_id": "...", "why_now": "...", "focus": "..."}]}"""


def _template_note(p: dict) -> dict:
    return {"why_now": f"Safety tier {p['tier']} ({p['harm']}), priority {p['priority']}, last spike {p['last_spike']}.",
            "focus": "Establish the affected model years, the severity, and any similar past recall."}


TRIAGE_COMPLAINTS = 2       # typical complaints per alert shown to triage (about 250 more tokens each)


def _typical_complaints(cluster_id: str) -> list[str]:
    """The alert's most typical complaints, shortened: they show triage what owners actually report."""
    try:
        df = q.cluster_complaints(cluster_id, k=TRIAGE_COMPLAINTS, harmful_extra=0)
    except Exception as e:                       # triage still works from the statistics alone
        log.warning("could not read typical complaints for %s: %s", cluster_id, e)
        return []
    return [" ".join(str(t).split())[:240] for t in df.get("narrative", [])]


def triage(state: SupervisorState) -> SupervisorState:
    picks = state["picks"]
    if not picks or state.get("dry_run"):
        return {"notes": {}, "trace": _trace(state, "triage: nothing to brief"),
                "_log": {"agent": "triage", "tool": "none", "summary": "nothing to brief", "status": "ok"}}
    rows = [{**{k: p[k] for k in ("cluster_id", "vehicle", "component", "complaints", "harm", "priority",
                                  "last_spike", "keywords")},
             "typical_complaints": _typical_complaints(p["cluster_id"])} for p in picks]
    try:
        out = llm.chat_json(TRIAGE_SYSTEM, json.dumps(rows, default=str), temperature=0.2, role="plan")
        got = {n.get("cluster_id"): n for n in out.get("notes", []) if isinstance(n, dict)}
        used = llm.last_model()
    except llm.LLMUnavailable:
        got, used = {}, "template (LLM unavailable)"
    notes = {}
    for p in picks:     # every chosen alert gets a note, written by the LLM or from the rules
        n = got.get(p["cluster_id"]) or {}
        t = _template_note(p)
        notes[p["cluster_id"]] = {"why_now": str(n.get("why_now") or t["why_now"])[:300],
                                  "focus": str(n.get("focus") or t["focus"])[:300]}
    msg = f"triage: briefed the investigator on {len(notes)} alert(s)"
    return {"notes": notes, "trace": _trace(state, msg),
            "_log": {"agent": "triage", "tool": used, "input": {"alerts": [p["cluster_id"] for p in picks]},
                     "summary": msg + ": " + " | ".join(f"{c}: {n['focus']}" for c, n in notes.items())}}


def dispatch(state: SupervisorState) -> SupervisorState:
    """Run the Investigator on the next chosen alert, with the Supervisor's note as guidance."""
    from vroomcheck.agents.investigator import investigate

    done = state.get("results", [])
    p = state["picks"][len(done)]
    note = state["notes"].get(p["cluster_id"], _template_note(p))
    guidance = f"Why now: {note['why_now']} Focus: {note['focus']}"
    t0 = time.perf_counter()
    try:
        b = investigate(p["cluster_id"], guidance=guidance, requested_by=state["run_id"])
        res = {"cluster_id": p["cluster_id"], "rank": p["rank"], "run_id": b["run_id"], "title": b.get("title"),
               "risk_level": b.get("risk_level"), "verified": len(b.get("claims", [])),
               "rejected": len(b.get("rejected_claims", [])), "tokens": b.get("tokens"), "status": "ok",
               "ai_limit": llm.hit_ai_limit(b)}
        summary = (f"investigated {p['cluster_id']} ({b['run_id']}): \"{b.get('title')}\", "
                   f"{res['verified']} verified claims")
    except Exception as e:                    # one failed investigation must not stop the others
        log.exception("investigation of %s failed", p["cluster_id"])
        res = {"cluster_id": p["cluster_id"], "rank": p["rank"], "status": "error", "error": repr(e)[:300]}
        summary = f"investigation of {p['cluster_id']} failed: {type(e).__name__}"
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return {"results": done + [res], "trace": _trace(state, f"dispatch: {summary}"),
            "_log": {"agent": "dispatch", "tool": "investigator", "summary": summary,
                     "input": {"cluster_id": p["cluster_id"], "rank": p["rank"], "guidance": guidance},
                     "status": res["status"], "skip_tokens": True}}


def report(state: SupervisorState) -> SupervisorState:
    results = state.get("results", [])
    ok = [r for r in results if r["status"] == "ok"]
    rep = {"run_id": state["run_id"], "ranked": state["ranked"], "picks": state["picks"],
           "notes": state.get("notes", {}), "results": results, "cap_note": state.get("cap_note"),
           "dry_run": bool(state.get("dry_run"))}
    if state.get("dry_run"):
        msg = f"report: dry run, would investigate {', '.join(p['cluster_id'] for p in state['picks']) or 'nothing'}"
    else:
        msg = (f"report: {len(ok)} of {len(results)} investigation(s) finished and are waiting in the Review queue"
               + (f"; {state['cap_note']}" if state.get("cap_note") else ""))
    return {"report": rep, "trace": _trace(state, msg),
            "_log": {"agent": "report", "tool": "rules", "summary": msg,
                     "input": {"investigated": [r["cluster_id"] for r in ok],
                               "failed": [r["cluster_id"] for r in results if r["status"] != "ok"]}}}


def _logged(name: str, fn):
    """Run a node and log it as one row in ML.AGENT_RUNS."""
    @functools.wraps(fn)
    def run(state: SupervisorState) -> SupervisorState:
        llm.take_usage()
        t0 = time.perf_counter()
        try:
            out = fn(state)
        except Exception as e:
            runlog.log_step(state["run_id"], name, seconds=time.perf_counter() - t0, status="error", error=repr(e))
            raise
        tin, tout = llm.take_usage()
        meta = out.pop("_log", {})
        if meta.get("skip_tokens"):        # an investigation logs its own tokens under its own run
            tin = tout = 0
        runlog.log_step(state["run_id"], meta.get("agent", name), tool=meta.get("tool"),
                        input=meta.get("input", {}), output_summary=meta.get("summary", ""),
                        tokens_in=tin, tokens_out=tout, seconds=time.perf_counter() - t0,
                        status=meta.get("status", "ok"))
        return out
    return run


def _after_triage(state: SupervisorState) -> str:
    return "report" if state.get("dry_run") or not state["picks"] else "dispatch"


def _after_dispatch(state: SupervisorState) -> str:
    return "dispatch" if len(state.get("results", [])) < len(state["picks"]) else "report"


def build_graph():
    g = StateGraph(SupervisorState)
    g.add_node("rank", _logged("supervisor", rank))
    g.add_node("triage", _logged("triage", triage))
    g.add_node("dispatch", _logged("dispatch", dispatch))
    g.add_node("report", _logged("report", report))
    g.set_entry_point("rank")
    g.add_edge("rank", "triage")
    g.add_conditional_edges("triage", _after_triage, {"dispatch": "dispatch", "report": "report"})
    g.add_conditional_edges("dispatch", _after_dispatch, {"dispatch": "dispatch", "report": "report"})
    g.add_edge("report", END)
    return g.compile()


_GRAPH = None


def supervise(batch: int | None = None, dry_run: bool = False) -> dict:
    """Rank the emerging alerts and investigate the top ones (none on a dry run). Returns the report."""
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    state = {"run_id": runlog.new_run_id("supervise"), "batch": batch or config.SUPERVISOR_BATCH,
             "dry_run": dry_run, "results": []}
    return _GRAPH.invoke(state, {"recursion_limit": 50})["report"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=None, help="alerts to investigate (default SUPERVISOR_BATCH)")
    ap.add_argument("--dry-run", action="store_true", help="rank only: no LLM calls, no investigations")
    args = ap.parse_args()
    rep = supervise(args.top, args.dry_run)
    for r in rep["ranked"][:SHOW_IN_RANKING]:
        print(f"{r['rank']:>3}. tier {r['tier']}  priority {r['priority']:>6}  {r['cluster_id']:<32} {r['harm']}"
              f"{'  (fresh brief, skipped)' if r['fresh_brief'] else ''}")
    for r in rep["results"]:
        print(json.dumps(r, default=str))
