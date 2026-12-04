"""How good are the agents' briefs? Five measures, saved to app/eval_results.json for the Evaluation page.

1. cost_speed       tokens, seconds, dollars, tool calls, guardrail steps and revisions per investigation,
                    from ML.AGENT_RUNS, split into runs on the free models and runs on OpenAI.
2. judged_claims    an independent, stronger model (EVAL_JUDGE_MODEL, gpt-6.2-astra) re-checks every published
                    claim of the saved Investigator briefs: is it supported by its evidence, and is every cited
                    recall, bulletin or investigation about the alert's failure? Briefs are grouped into those
                    written before and after the relevance check (4 Dec).
3. verifier_catch   planted mistakes: real verified claims are altered (a wrong number, an off-topic record, an
                    invented recall) and given to the verifier, which should reject them, while the unaltered
                    claims should still pass. Run for the OpenAI verifier and the free one.
4. recalled_alerts  the Investigator runs on alerts that were later recalled, without being told which recall:
                    does it find and cite that recall, and does it name the model years the recall covers?
                    (precision, recall and Jaccard against the recall's model years, next to the two
                    detection-only methods: the cluster's whole year span and the binomial test's years.)
5. summary          the headline numbers.

    python scripts/evaluate_agents.py                  # everything, including the recalled-alert runs
    python scripts/evaluate_agents.py --no-new-runs    # only the measures on existing runs and briefs
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from vroomcheck import config
from vroomcheck.agents import llm

log = logging.getLogger(__name__)
RESULTS_PATH = Path(config.ROOT) / "app" / "eval_results.json"
RELEVANCE_FIX = "20261204T0728"   # first run with the relevance check (UTC, as in run IDs like investigate-20261204T072850-…)


def after_relevance_fix(run_id: str) -> bool:
    """Run IDs carry their UTC start time; the warehouse's saved_at is in Pacific time, so use the ID."""
    m = re.search(r"(\d{8}T\d{4})", run_id or "")
    return bool(m) and m.group(1) >= RELEVANCE_FIX
USAGE: list[tuple[str, int, int]] = []             # (model, tokens in, tokens out) of the evaluation's own calls


def _record_usage() -> None:
    tin, tout = llm.take_usage()
    if tin or tout:
        USAGE.append((llm.last_model(), tin, tout))


def _con():
    from vroomcheck.db import agent_connection     # read-only role

    return agent_connection()


# ---------------------------------------------------------------- 1. cost and speed
def run_cost(steps: pd.DataFrame) -> float:
    """Dollars spent by one run's steps: priced models only (free Groq and Gemini cost nothing)."""
    cost = 0.0
    for r in steps.itertuples():
        price = config.MODEL_PRICES.get(str(r.tool))
        if price:
            cost += (r.tokens_in * price[0] + r.tokens_out * price[1]) / 1e6
    return cost


def summarize_runs(steps: pd.DataFrame) -> pd.DataFrame:
    """One row per investigation: tokens, seconds, cost, tool calls, guardrail steps, revisions, models."""
    rows = []
    for run_id, s in steps.groupby("run_id"):
        models = sorted({str(t) for t in s.tool if str(t).startswith(("gpt-", "openai/", "gemini"))})
        rows.append({"run_id": run_id, "started": str(s.created_at.min())[:16],
                     "tokens": int(s.tokens_in.sum() + s.tokens_out.sum()), "seconds": round(float(s.seconds.sum()), 1),
                     "cost": round(run_cost(s), 4), "tool_calls": int((s.agent == "tool").sum()),
                     "guardrail_steps": int((s.status == "guardrail").sum()),
                     "revisions": int((s.agent == "revise").sum()),
                     "openai": any(m.startswith("gpt-") for m in models), "models": ", ".join(models)})
    return pd.DataFrame(rows)


def cost_speed() -> dict:
    steps = _con().execute("""select run_id, agent, tool, status, tokens_in, tokens_out, seconds, created_at
                              from ml.agent_runs where run_id like 'investigate-%'""").df()
    runs = summarize_runs(steps)
    runs = runs[runs.tool_calls > 0]                  # leave out runs that stopped before any tool call
    out = {"runs": runs.to_dict("records")}
    for name, part in (("free", runs[~runs.openai]), ("openai", runs[runs.openai])):
        if part.empty:
            continue
        out[name] = {"investigations": len(part), "median_tokens": int(part.tokens.median()),
                     "median_seconds": round(float(part.seconds.median()), 1),
                     "mean_cost": round(float(part.cost.mean()), 4), "mean_tool_calls": round(float(part.tool_calls.mean()), 1),
                     "guardrail_rate": round(float((part.guardrail_steps > 0).mean()), 2),
                     "revision_rate": round(float((part.revisions > 0).mean()), 2)}
    return out


# ---------------------------------------------------------------- 2. independent judge
JUDGE_SYSTEM = """You are an independent auditor of vehicle-safety defect briefs written by an AI system.
You get the ALERT (vehicle and the failure owners report) and the brief's published CLAIMS, each with the
evidence records it cites. For each claim answer:
  supported: does the cited evidence directly support everything the claim states (numbers, dates, makes,
             status, words like "most" or "primarily")?
  relevant:  is every cited recall (R-), bulletin (T-) and investigation (I-) about the alert's failure or a
             closely similar failure mode? (true for claims citing only complaints C- and statistics A-/F-)
Be strict and literal. Reply with JSON only:
{"results": [{"index": int, "supported": true|false, "relevant": true|false, "note": "<short reason>"}]}"""


def _judge(system: str, user: str) -> dict:
    """Ask the evaluation judge (an OpenAI model) for JSON; fall back to the verify role's models."""
    llm.take_usage()
    llm._local.effort = "medium"
    try:
        if config.OPENAI_API_KEY:
            out = llm._call_openai(config.EVAL_JUDGE_MODEL, system, user, 0.0)
            llm._local.last_model = config.EVAL_JUDGE_MODEL
            _record_usage()
            return out
    except Exception as e:                            # noqa: BLE001 - any failure: use the normal chain
        log.warning("judge %s failed (%s); using the verify role's models", config.EVAL_JUDGE_MODEL, e)
    out = llm.chat_json(system, user, role="verify")
    _record_usage()
    return out


def _alert_context(brief: dict) -> dict:
    """The same alert description the verifier gets: vehicle, component, keywords, typical owner reports."""
    from vroomcheck.agents.graph import failure_context

    return failure_context({"alert": _alert_source(brief), "evidence": brief.get("evidence", {})})


def _verifier_view(brief: dict, cites: list[str]) -> dict:
    from vroomcheck.agents.graph import _verifier_record

    ev = brief.get("evidence", {})
    return {x: _verifier_record(ev[x]) for x in cites if x in ev}


def investigator_briefs(include_evaluation: bool = True) -> list[dict]:
    """Every saved Investigator brief (optionally without the evaluation's own runs), oldest first."""
    df = _con().execute(f"""select run_id, brief, saved_at from ml.brief_runs
                            where brief:agent::string = 'investigator'
                              {"" if include_evaluation else
                               "and coalesce(brief:requested_by::string, '') not like 'evaluation%'"}
                            order by saved_at""").df()
    out = []
    for r in df.itertuples():
        b = json.loads(r.brief)
        b["_saved_at"] = pd.Timestamp(r.saved_at)
        out.append(b)
    return out


def judged_claims(briefs: list[dict], previous: list[dict] | None = None) -> dict:
    """Judge every brief's claims; briefs already judged in `previous` (same run ID) are reused, not paid for again."""
    rows, seen = [], {}
    for r in previous or []:
        seen.setdefault(r["run_id"], []).append(r)
    for b in briefs:
        claims = b.get("claims", [])
        if not claims:
            continue
        if b["run_id"] in seen:
            rows.extend(seen[b["run_id"]])
            continue
        payload = {"alert": _alert_context(b),
                   "claims": [{"index": i, "claim": c["text"], "evidence": _verifier_view(b, c.get("citations", []))}
                              for i, c in enumerate(claims)]}
        try:
            res = {r["index"]: r for r in _judge(JUDGE_SYSTEM, json.dumps(payload, default=str)).get("results", [])}
        except Exception as e:                        # noqa: BLE001 - one failed brief must not stop the rest
            log.warning("judging %s failed: %s", b["run_id"], e)
            continue
        era = "after relevance check" if after_relevance_fix(b["run_id"]) else "before relevance check"
        for i, c in enumerate(claims):
            v = res.get(i, {})
            rows.append({"run_id": b["run_id"], "cluster_id": b["cluster_id"], "era": era, "claim": c["text"],
                         "cites_records": any(x[:2] in ("R-", "T-", "I-") for x in c.get("citations", [])),
                         "supported": bool(v.get("supported")), "relevant": v.get("relevant") is not False,
                         "note": str(v.get("note", ""))[:300]})
    df = pd.DataFrame(rows)
    out = {"judge_model": config.EVAL_JUDGE_MODEL, "claims": rows}
    if df.empty:
        return out
    for era, part in df.groupby("era"):
        rec = part[part.cites_records]
        out[era] = {"briefs": part.run_id.nunique(), "claims": len(part),
                    "supported_rate": round(float(part.supported.mean()), 3),
                    "record_claims": len(rec),
                    "relevant_rate": round(float(rec.relevant.mean()), 3) if len(rec) else None}
    return out


# ---------------------------------------------------------------- 3. planted mistakes
NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
INVENTED = " NHTSA has already ordered a recall for this exact defect."


def plant_mistakes(brief: dict, max_claims: int = 3) -> list[dict]:
    """Controls (the real verified claims, which should pass) and three kinds of planted mistake."""
    ev = brief.get("evidence", {})
    claims = brief.get("claims", [])[:max_claims]
    cited = {x for c in brief.get("claims", []) for x in c.get("citations", [])}
    unused = [k for k in ev if k[:2] in ("R-", "T-", "I-") and k not in cited]   # found but judged irrelevant
    out = []
    for c in claims:
        cites = list(c.get("citations", []))
        out.append({"kind": "control", "text": c["text"], "citations": cites})
        m = NUMBER.search(c["text"])
        if m and not m.group(0).startswith("20"):                 # change a count, not a year
            wrong = str(int(float(m.group(0))) * 3 + 7)
            out.append({"kind": "wrong number", "text": c["text"][:m.start()] + wrong + c["text"][m.end():],
                        "citations": cites})
        out.append({"kind": "invented fact", "text": c["text"].rstrip(".") + "." + INVENTED, "citations": cites})
    if unused:
        rid = unused[0]
        desc = str(ev[rid].get("subject") or ev[rid].get("text") or "")[:160]
        out.append({"kind": "off-topic record", "citations": [rid],
                    "text": f"{rid} shows the same defect on this vehicle: {desc}"})
    return out


def verifier_catch(briefs: list[dict], verifiers: dict[str, str]) -> dict:
    """Share of planted mistakes each verifier rejects, and share of controls it wrongly rejects."""
    import os

    from vroomcheck.agents import graph

    rows = []
    for name, model in verifiers.items():
        old = os.environ.get("VC_MODEL_VERIFY")
        os.environ["VC_MODEL_VERIFY"] = model
        try:
            for b in briefs:
                planted = plant_mistakes(b)
                if not planted:
                    continue
                state = {"evidence": b["evidence"], "trace": [], "draft": {"claims": planted, "summary": ""},
                         "alert": _alert_source(b)}
                llm.take_usage()
                checked = graph.verifier_agent(state)["verification"]["claims"]
                _record_usage()
                for p, c in zip(planted, checked):
                    rows.append({"verifier": name, "model_used": llm.last_model(), "kind": p["kind"],
                                 "rejected": c["verdict"] == "rejected", "reason": str(c.get("reason", ""))[:200]})
        finally:
            if old is None:
                os.environ.pop("VC_MODEL_VERIFY", None)
            else:
                os.environ["VC_MODEL_VERIFY"] = old
    df = pd.DataFrame(rows)
    out = {"rows": rows}
    groups = df.groupby("verifier") if not df.empty else []
    for name, part in groups:
        mistakes = part[part.kind != "control"]
        controls = part[part.kind == "control"]
        out[name] = {"catch_rate": round(float(mistakes.rejected.mean()), 3) if len(mistakes) else None,
                     "false_rejection_rate": round(float(controls.rejected.mean()), 3) if len(controls) else None,
                     "by_kind": {k: round(float(g.rejected.mean()), 3) for k, g in mistakes.groupby("kind")},
                     "planted": len(mistakes), "controls": len(controls)}
    return out


_alert_ctx_cache: dict[str, dict] = {}


def _alert_source(brief: dict) -> dict:
    """The alert record the verifier's failure_context reads, with the brief's typical complaints."""
    from vroomcheck.services import queries as q

    cid = brief["cluster_id"]
    if cid not in _alert_ctx_cache:
        _alert_ctx_cache[cid] = q.get_cluster(cid) or {}
    typical = [f"{k}: {str(v.get('text', ''))[:200]}" for k, v in brief.get("evidence", {}).items()
               if k.startswith("C-") and "typical" in str(v.get("selected_as", ""))][:3]
    return {**_alert_ctx_cache[cid], "typical_complaints": typical}


# ---------------------------------------------------------------- 4. alerts that were later recalled
def recalled_sample(n: int = 8) -> pd.DataFrame:
    """Recalled alerts whose complaints cite the recall (the most reliable match), largest first, one per
    make where possible, with the model years the recall covers for that vehicle."""
    df = _con().execute(f"""
        select a.cluster_id, a.make, a.model, a.size, a.min_model_year, a.max_model_year,
               a.matched_campno as campno, a.matched_recall_date as recall_date,
               array_agg(distinct v.model_year) within group (order by v.model_year) as recall_years
        from ml.alerts a
        join marts.bridge_recall_vehicle v
          on v.campno = a.matched_campno and v.make = a.make and v.model = a.model and v.model_year >= ?
        where a.status = 'RECALLED' and a.match_method = 'cited' and a.size >= 20
          and a.matched_recall_date >= '2021-01-01'
        group by all order by a.size desc limit 40""", [config.MIN_MODEL_YEAR]).df()
    df["recall_years"] = df.recall_years.apply(lambda v: json.loads(v) if isinstance(v, str) else list(v))
    first = df.drop_duplicates("make").head(n)
    return pd.concat([first, df[~df.cluster_id.isin(first.cluster_id)]]).head(n).reset_index(drop=True)


def year_scores(named: set[int], actual: set[int]) -> dict:
    """Precision, recall and Jaccard of the model years named against those the recall covers."""
    if not named or not actual:
        return {"years_named": len(named), "precision": 0.0, "recall": 0.0, "jaccard": 0.0}
    hit = len(named & actual)
    return {"years_named": len(named), "precision": round(hit / len(named), 3),
            "recall": round(hit / len(actual), 3), "jaccard": round(hit / len(named | actual), 3)}


def score_recalled(case: dict, brief: dict, binomial_years: set[int]) -> dict:
    """How one Investigator brief did on an alert that was later recalled."""
    rid = f"R-{case['campno']}"
    cited = {x for c in brief.get("claims", []) for x in c.get("citations", [])}
    actual = {int(y) for y in case["recall_years"]}
    span = set(range(int(case["min_model_year"]), int(case["max_model_year"]) + 1))
    named = {int(y) for y in brief.get("affected_model_years") or [] if str(y).isdigit()}
    return {"cluster_id": case["cluster_id"], "campno": case["campno"], "run_id": brief.get("run_id"),
            "title": brief.get("title"), "recall_found": rid in brief.get("evidence", {}), "recall_cited": rid in cited,
            "recall_years": sorted(actual),
            "investigator": {**year_scores(named, actual), "years": sorted(named)},
            "binomial": {**year_scores(binomial_years or span, actual), "years": sorted(binomial_years or span)},
            "cluster_span": {**year_scores(span, actual), "years": sorted(span)}}


def recalled_alerts(n: int = 8, new_runs: bool = True, rerun: bool = False, rerun_only: list[str] | None = None) -> dict:
    from vroomcheck.agents.investigator import investigate
    from vroomcheck.services import queries as q

    sample = recalled_sample(n)
    years = _con().execute("select cluster_id, model_year from ml.cluster_model_years where is_elevated").df()
    elevated = years.groupby("cluster_id").model_year.apply(lambda s: {int(y) for y in s}).to_dict()
    done = {}
    for r in [] if rerun else _con().execute("""select brief:cluster_id::string as cid, run_id, brief from ml.brief_runs
                               where brief:requested_by::string like 'evaluation%' order by saved_at""").df().itertuples():
        done[r.cid] = json.loads(r.brief)              # reuse the latest evaluation brief for each alert
    results = []
    for case in sample.to_dict("records"):
        brief = None if case["cluster_id"] in (rerun_only or []) else done.get(case["cluster_id"])
        new = brief is None and new_runs
        if new:
            t0 = time.perf_counter()
            try:
                brief = investigate(case["cluster_id"], requested_by=f"evaluation-{datetime.now():%Y%m%d}",
                                    hide_recall=True)
            except Exception as e:                    # noqa: BLE001
                log.exception("evaluation run on %s failed: %s", case["cluster_id"], e)
                continue
            log.info("evaluated %s in %.0fs", case["cluster_id"], time.perf_counter() - t0)
        if brief is None:
            continue
        results.append({**score_recalled(case, brief, elevated.get(case["cluster_id"], set())), "new_run": new})
    out = {"cases": results, "sample": len(sample)}
    if results:
        df = pd.DataFrame(results)
        out["recall_found_rate"] = round(float(df.recall_found.mean()), 3)
        out["recall_cited_rate"] = round(float(df.recall_cited.mean()), 3)
        for method in ("investigator", "binomial", "cluster_span"):
            m = pd.DataFrame(list(df[method]))
            out[method] = {k: round(float(m[k].mean()), 3) for k in ("years_named", "precision", "recall", "jaccard")}
    return out


# ---------------------------------------------------------------- all together
def usage_cost(usage: list[tuple[str, int, int]]) -> float:
    return round(sum((tin * config.MODEL_PRICES.get(m, (0, 0))[0] + tout * config.MODEL_PRICES.get(m, (0, 0))[1]) / 1e6
                     for m, tin, tout in usage), 4)


def evaluate(new_runs: bool = True, recalled_n: int = 8, rerun_recalled: bool = False,
             label: str | None = None, rerun_only: list[str] | None = None) -> dict:
    """Run the evaluation and save it. With rerun_recalled the recalled alerts are investigated again (after a
    change to the agents), and the previous results are kept under "recalled_alerts_before" for comparison.
    Briefs the judge already scored, and the verifier check, are reused from the previous results."""
    USAGE.clear()
    t0 = time.perf_counter()
    prev = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}
    recalled = recalled_alerts(recalled_n, new_runs, rerun=rerun_recalled, rerun_only=rerun_only)   # first: its runs count in cost
    if label:
        recalled["label"] = label
    briefs = investigator_briefs(include_evaluation=True)
    catch = prev.get("verifier_catch") or verifier_catch(
        [b for b in briefs if not str(b.get("requested_by", "")).startswith("evaluation")][-6:],
        {"OpenAI verifier": f"openai:{config.OPENAI_MODEL}", "Free verifier": f"groq:{config.GROQ_FAST_MODEL}"})
    results = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "cost_speed": cost_speed(),
               "judged_claims": judged_claims(briefs, prev.get("judged_claims", {}).get("claims")),
               "verifier_catch": catch,
               "recalled_alerts": recalled}
    history = list(prev.get("recalled_alerts_history", []))       # every earlier round, oldest first
    if rerun_recalled and prev.get("recalled_alerts"):
        if prev.get("recalled_alerts_before"):                       # keep the round that is about to drop off
            history.append(prev["recalled_alerts_before"])
        results["recalled_alerts_before"] = prev["recalled_alerts"]
    elif prev.get("recalled_alerts_before"):
        results["recalled_alerts_before"] = prev["recalled_alerts_before"]
    if history:
        results["recalled_alerts_history"] = history
    rec = results["recalled_alerts"].get("cases", [])
    new_ids = {c.get("run_id") for c in rec if c.get("new_run")}     # runs made in this round, not reused ones
    run_cost_new = sum(r["cost"] for r in results["cost_speed"]["runs"] if r["run_id"] in new_ids)
    results["evaluation_cost_before"] = prev.get("evaluation_cost_before", []) + (
        [prev["evaluation_cost"]] if prev.get("evaluation_cost") else [])
    results["evaluation_cost"] = {"seconds": round(time.perf_counter() - t0),
                                  "judge_and_checks_dollars": usage_cost(USAGE),
                                  "recalled_runs_dollars": round(run_cost_new, 4),
                                  "calls": [{"model": m, "tokens_in": a, "tokens_out": b} for m, a, b in USAGE]}
    RESULTS_PATH.write_text(json.dumps(results, indent=1, default=str) + "\n", encoding="utf-8")
    return results
