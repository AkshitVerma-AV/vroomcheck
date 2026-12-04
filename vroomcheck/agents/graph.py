"""Defect-brief agents, orchestrated with LangGraph.

    signal_agent ─► retrieval_agent ─► drafting_agent ─► verifier_agent ─► publish
                                             ▲                  │
                                             └── retry (≤2) ────┘  if too many claims rejected

* signal_agent     pulls the cluster statistics and its most representative and
                   most harmful complaints from the warehouse.
* retrieval_agent  RAG step: past recalls most similar to the cluster centroid
                   (any manufacturer), recalls / TSBs / investigations on the
                   same vehicle line.
* drafting_agent   LLM writes a brief as JSON; every claim must cite evidence IDs.
* verifier_agent   guardrail: rejects any claim whose citations are missing,
                   unknown, or (when an LLM is available) not supported by the
                   cited text. Only verified claims reach the user.

Evidence IDs are typed so the verifier can resolve them:
    C-<ODINO> complaint · R-<CAMPNO> recall · T-<NHTSA_ID> bulletin · I-<ACTION_NUMBER> investigation
"""
from __future__ import annotations

import functools
import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, StateGraph

from vroomcheck.agents import llm, runlog
from vroomcheck.detection.text import strip_recall_intro
from vroomcheck.services import queries as q

log = logging.getLogger(__name__)
ID_RE = re.compile(r"\b([CRTI])-([A-Z0-9]+)\b")
MAX_ATTEMPTS = 2
MAX_REJECT_RATE = 0.3


class BriefState(TypedDict, total=False):
    run_id: str
    cluster_id: str
    cluster: dict
    evidence: dict[str, dict]          # evidence_id -> record
    draft: dict
    verification: dict
    attempts: int
    draft_model: str
    feedback: str
    brief: dict
    trace: list[str]


def _short(t: Any, n: int = 450) -> str:
    t = "" if t is None else str(t)
    return t if len(t) <= n else t[:n] + "..."


def _date(d: Any) -> str | None:
    """ISO date string, or None for a missing value (None, NaN, NaT)."""
    if d is None or (not isinstance(d, str) and d != d):
        return None
    return str(d)[:10]


def investigation_status(opened: Any, closed: Any, campno: Any) -> str:
    """Plain-language status, so neither the drafting LLM nor the verifier can mistake a closed probe for an open one."""
    o, c = _date(opened), _date(closed)
    recall = campno if isinstance(campno, str) and campno.strip() else None
    if c is None:
        return f"Opened {o}; still open." if o else "Still open."
    outcome = f"led to recall {recall}" if recall else "without a recall"
    return f"Opened {o}; closed {c} {outcome}." if o else f"Closed {c} {outcome}."


def _log(state: BriefState, msg: str) -> list[str]:
    log.info(msg)
    return state.get("trace", []) + [msg]


# ---------------------------------------------------------------- agents
def signal_agent(state: BriefState) -> BriefState:
    cid = state["cluster_id"]
    c = q.get_cluster(cid)
    if c is None:
        raise ValueError(f"unknown cluster {cid}")
    complaints = q.cluster_complaints(cid)
    ev = {}
    for r in complaints.itertuples():
        ev[f"C-{r.odino}"] = {
            "type": "complaint", "date": str(r.received_date), "model_year": int(r.model_year),
            "component": r.primary_component, "crash": bool(r.is_crash), "fire": bool(r.is_fire),
            "injured": int(r.injured), "deaths": int(r.deaths), "selected_as": r.why,
            "text": _short(r.narrative, 600),
        }
    m = q.cluster_monthly(cid)
    recent = m.tail(12)
    c["monthly_last_12"] = {str(k.date()): int(v) for k, v in zip(recent.month, recent.n)}
    c["spike_months"] = [str(x.date()) for x in m.loc[m.is_spike, "month"].tail(6)]
    trace = _log(state, f"signal_agent: cluster {cid} size={c['size']} with {len(ev)} evidence complaints")
    return {"cluster": c, "evidence": ev, "trace": trace, "attempts": 0}


def retrieval_agent(state: BriefState) -> BriefState:
    c, ev = state["cluster"], dict(state["evidence"])
    vec = q.cluster_centroid(state["cluster_id"])
    # (a) past recalls most similar to this failure pattern, any manufacturer (competency Q3)
    for r in q.similar_recalls(vec, k=5).itertuples():
        ev[f"R-{r.campno}"] = {"type": "recall", "scope": "similar past recall (any make)",
                               "date": str(r.recall_date), "makes": r.makes, "component": r.component_tops,
                               "similarity": round(float(r.similarity), 3),
                               "text": _short(strip_recall_intro(r.defect_summary), 500), "consequence": _short(r.consequence_summary, 250)}
    # (b) recalls on this same vehicle line
    for r in q.cluster_recall_matches(state["cluster_id"]).head(3).itertuples():
        key = f"R-{r.campno}"
        ev.setdefault(key, {"type": "recall", "scope": "same vehicle line",
                            "date": str(r.recall_date), "component": r.component_tops,
                            "similarity": round(float(r.similarity), 3),
                            "text": _short(strip_recall_intro(r.defect_summary), 500)})
    # (c) service bulletins on the same line, re-ranked by semantic similarity to the cluster
    tsbs = q.related_tsbs(c["make"], c["model"], int(c["min_model_year"]), int(c["max_model_year"]), None)
    if not tsbs.empty:
        from vroomcheck.detection.embed import embed_texts

        sims = embed_texts([str(s).lower()[:800] for s in tsbs.summary]) @ vec
        tsbs = tsbs.assign(similarity=sims).sort_values("similarity", ascending=False).head(3)
        for r in tsbs.itertuples():
            ev[f"T-{r.nhtsa_id}"] = {"type": "service_bulletin", "doc": r.tsb_document_id,
                                     "date": str(r.communication_date), "component": r.component_tops,
                                     "similarity": round(float(r.similarity), 3), "text": _short(r.summary, 500)}
    # (d) NHTSA investigations on the same line (timeline check)
    inv = q.related_investigations(c["make"], c["model"], int(c["min_model_year"]), int(c["max_model_year"]))
    for r in inv.head(3).itertuples():
        status = investigation_status(r.opened_date, r.closed_date, r.campno)
        ev[f"I-{r.action_number}"] = {"type": "investigation", "opened": _date(r.opened_date),
                                      "closed": _date(r.closed_date), "recall": r.campno,
                                      "status": "open" if _date(r.closed_date) is None else "closed",
                                      "component": r.component_tops,
                                      "text": f"{_short(r.subject, 200)}. {status}"}
    n_new = len(ev) - len(state["evidence"])
    return {"evidence": ev, "trace": _log(state, f"retrieval_agent: added {n_new} recall/TSB/investigation documents")}


DRAFT_SYSTEM = """You are a vehicle-safety analyst writing an early-warning defect brief for NHTSA-style reviewers.
Use ONLY the evidence provided. Every claim must cite one or more evidence IDs exactly as given
(e.g. C-11234567, R-23V456000, T-10234567, I-PE23010). Do not invent IDs, numbers or facts.
Cite a recall, bulletin or investigation only if it is about the same failure as the cluster (or a closely
similar failure mode); leave out records about other parts, symptoms or vehicles.
State dates and statuses exactly as the evidence gives them: call an investigation open or active only
if its status is "open"; for a closed one say when it closed and whether it led to a recall.
Name the failure the way the complaints describe it, in the title, the summary and the claims. The NHTSA
component label is only how owners filed their complaints, and it can be wrong (sudden acceleration filed under
"Forward Collision Avoidance"): keep it out of the title unless it matches what owners describe, and if it
differs, mention it once as "filed under <label>".
Return JSON with keys:
  title (string, <= 12 words: the vehicle and the failure owners describe, not the NHTSA component label),
  risk_level ("HIGH" | "MEDIUM" | "LOW"),
  summary (2-3 sentences, no citations needed),
  claims (list of {"text": string, "citations": [ids]}; 4-7 claims covering: the failure mode,
          conditions / mileage, safety consequence, any similar past recall, any related bulletin or investigation),
  recommended_action (string: the next step for a safety regulator or the manufacturer's safety team,
          e.g. open a preliminary evaluation, request field reports and warranty data from the manufacturer,
          check whether an existing recall on THIS vehicle covers it, or keep monitoring for crashes. A recall
          from another manufacturer or on another vehicle is a precedent, never a remedy: only a recall on this
          same vehicle can cover these complaints. Don't order a recall, suspend sales or tell owners to stop
          driving; those are decisions for the regulator after an investigation. Never tell owners to disable,
          switch off or bypass a safety system, and never give mechanical or driving advice)."""


def _template_draft(c: dict, ev: dict) -> dict:
    """Deterministic draft used when no LLM key is configured."""
    comp = [k for k, v in ev.items() if v["type"] == "complaint"]
    harm = [k for k in comp if ev[k]["crash"] or ev[k]["fire"] or ev[k]["injured"]]
    rec = [k for k, v in ev.items() if v["type"] == "recall"]
    tsb = [k for k, v in ev.items() if v["type"] == "service_bulletin"]
    claims = [{"text": f"Owners of {c['min_model_year']}-{c['max_model_year']} {c['make']} {c['model']} describe a "
                       f"recurring {str(c['top_component']).lower()} problem ({c['keywords']}).",
               "citations": comp[:3]}]
    if harm:
        claims.append({"text": "Some reports involve a crash, fire or injury.", "citations": harm[:3]})
    if rec:
        top = rec[0]
        claims.append({"text": f"The most similar past recall ({top[2:]}, {ev[top]['makes'] if 'makes' in ev[top] else ''}) "
                               f"concerned: {ev[top]['text'][:160]}", "citations": [top]})
    if tsb:
        claims.append({"text": f"A related manufacturer bulletin exists: {ev[tsb[0]]['text'][:160]}",
                       "citations": [tsb[0]]})
    risk = "HIGH" if (c["n_crash"] + c["n_fire"] + c["n_injured"]) > 5 else "MEDIUM"
    return {"title": f"{c['make'].title()} {c['model'].title()} {str(c['top_component']).title()} complaint cluster",
            "risk_level": risk,
            "summary": f"{c['size']} complaints cluster around {c['keywords']}. Status: {c['status']}.",
            "claims": claims,
            "recommended_action": "Analyst review of the cited complaints; consider a preliminary evaluation."}


def drafting_agent(state: BriefState) -> BriefState:
    c, ev = state["cluster"], state["evidence"]
    attempts = state.get("attempts", 0) + 1
    if llm.active_provider() == "offline":
        draft = _template_draft(c, ev)
    else:
        stats = {k: c.get(k) for k in ("make", "model", "min_model_year", "max_model_year", "size", "top_component",
                                        "keywords", "n_crash", "n_fire", "n_injured", "n_deaths", "status",
                                        "first_spike_month", "last_spike_month", "monthly_last_12", "spike_months")}
        user = (f"CLUSTER STATISTICS (from the warehouse, may be stated without citation):\n"
                f"{json.dumps(stats, default=str)}\n\nEVIDENCE:\n{json.dumps(ev, default=str, indent=1)}")
        if state.get("feedback"):
            user += f"\n\nYOUR PREVIOUS DRAFT WAS REJECTED BY THE VERIFIER:\n{state['feedback']}\nFix these problems."
        try:
            draft = llm.chat_json(DRAFT_SYSTEM, user, role="draft")
            used = llm.last_model()
        except llm.LLMUnavailable as e:      # every model rate-limited: still publish, clearly labelled
            log.warning("drafting fell back to the template: %s", e)
            draft, used = _template_draft(c, ev), "template (LLM unavailable)"
    used = used if llm.active_provider() != "offline" else "template"
    return {"draft": draft, "attempts": attempts, "draft_model": used,
            "trace": _log(state, f"drafting_agent: attempt {attempts} produced {len(draft.get('claims', []))} claims "
                                 f"via {used}")}


VERIFY_SYSTEM = """You check the claims in a vehicle-safety defect brief. You get the ALERT (the vehicle and
the failure its owners report) and the CLAIMS, each with the evidence it cites. For each claim decide:
1. verdict: "supported" only if the cited evidence directly supports the claim, including its dates,
   status, numbers and makes (a claim that an investigation is open or active is unsupported when its
   status is "closed"; a model year may be called elevated only if the evidence marks it ELEVATED);
   otherwise "unsupported".
2. relevant: true only if every recall (R-), service bulletin (T-) and investigation (I-) the claim cites
   is about the same failure as the alert, or a closely similar failure mode (another maker's recall for
   the same symptom counts). false if a cited record is about a different part or symptom, even on the same
   vehicle, or about another vehicle presented as evidence for this one. Claims citing only complaints (C-)
   and statistics (A-, F-) are relevant.
For a supported claim that is not relevant, start the reason with "Off-topic:".
Return JSON: {"results": [{"index": int, "verdict": "supported"|"unsupported", "relevant": true|false,
"reason": string}]}"""


def failure_context(state: BriefState) -> dict:
    """The alert's vehicle and failure, so the verifier can tell whether a cited recall, bulletin or
    investigation is about it (the Investigator's state has "alert", the quick brief's "cluster")."""
    a = state.get("alert") or state.get("cluster") or {}
    reports = list(a.get("typical_complaints") or [])[:3]
    if not reports:
        reports = [f"{k}: {str(v.get('text', ''))[:200]}" for k, v in state.get("evidence", {}).items()
                   if k.startswith("C-") and v.get("selected_as") == "representative"][:3]
    return {"vehicle": f"{a.get('min_model_year')}-{a.get('max_model_year')} {a.get('make')} {a.get('model')}",
            "component": a.get("top_component"), "keywords": a.get("keywords"), "owner_reports": reports}


def _judge(v: dict | None) -> tuple[str, str, bool]:
    """(verdict, reason, off_topic) from one verifier result: verified only if supported AND relevant."""
    if not v:
        return "rejected", "not confirmed by verifier", False
    reason = str(v.get("reason") or "")
    if v.get("verdict") != "supported":
        return "rejected", reason or "not supported by the cited evidence", False
    if v.get("relevant") is False:
        return "rejected", reason if reason.lower().startswith("off-topic") else f"Off-topic: {reason}", True
    return "verified", reason, False


_VERIFIER_FIELDS = ("type", "text", "subject", "date", "opened", "closed", "status", "recall", "led_to_recall",
                    "makes", "model_year", "component", "consequence",
                    # complaint facts kept outside the narrative (the evaluation found a correct "65,000 miles"
                    # claim rejected because the verifier saw only the text)
                    "vehicle", "received", "miles", "crash", "fire", "injured", "deaths",
                    # a recall's covered model years and size (the evaluation found correct claims about the right
                    # recall rejected as "does not list covered model years": the field was never shown)
                    "model_years", "models", "vehicles_affected")


def _verifier_record(e: dict) -> dict:
    """The parts of an evidence record the verifier needs to check a claim (skips empty and scoring fields)."""
    rec = {k: e[k] for k in _VERIFIER_FIELDS if e.get(k) not in (None, "", "None", "nan")}
    if e.get("type") == "investigation" and "status" not in rec:
        # the Investigator's tool records carry dates but no status: derive it, worded as in the quick brief
        rec["status"] = "closed" if _date(e.get("closed")) else "open"
        rec["status_detail"] = investigation_status(e.get("opened"), e.get("closed"),
                                                    e.get("recall") or e.get("led_to_recall"))
    return rec


# A recommendation must never tell owners to switch off a safety system (in testing the writer once advised
# "disabling the forward collision avoidance system"). Prompts ask for regulator-style actions; this check
# makes sure an unsafe one is never published.
_UNSAFE_ACTION = re.compile(r"\b(disable|disabling|deactivate|deactivating|switch(ing)?\s+off|turn(ing)?\s+off|"
                            r"bypass(ing)?)\b", re.I)
SAFE_ACTION = ("Open a preliminary evaluation: review the cited complaints, request field reports and warranty data "
               "from the manufacturer, and check whether an existing recall on this vehicle covers this failure.")


def safe_action(text: str | None) -> tuple[str, str | None]:
    """The recommended action to publish, and why it was replaced (None if it was kept)."""
    text = (text or "").strip()
    if not text:
        return SAFE_ACTION, "no recommended action was written"
    m = _UNSAFE_ACTION.search(text)
    if m:
        return SAFE_ACTION, f"replaced: the draft advised '{m.group(0)}' a safety system or part"
    return text, None


# Titles come back from the model in mixed styles; in testing one was all capitals ("WRANGLER 4XE POWERTRAIN
# ISSUE"). An all-capitals title is rewritten in title case, keeping vehicle names and acronyms as they are written.
_TITLE_KEEP = {"ID.4", "ID.BUZZ", "SD", "HD", "MDX", "RDX", "TLX", "AWD", "FWD", "RWD", "4WD", "AEB", "ACC", "EV", "HEV",
               "PHEV", "NHTSA", "ODI", "ABS", "ESC", "CVT", "SUV", "GMC", "BMW", "VW", "LED", "CR-V", "HR-V", "C-HR",
               "RAV4", "BMS", "ADAS", "MY", "US", "USB", "TPMS", "DIC", "ECU", "PCM", "TCM", "BCM"}
_TITLE_LOWER = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with", "vs"}


def _title_word(word: str, first: bool) -> str:
    core = word.strip("()[]:,;'\"")
    if core.upper() in _TITLE_KEEP:
        return word.replace(core, core.upper())
    if any(ch.isdigit() for ch in core):                 # model codes: F-250, 4XE -> F-250, 4xe
        return word.replace(core, core[0] + core[1:].lower() if core[0].isdigit() else core[:1] + core[1:])
    if not first and core.lower() in _TITLE_LOWER:
        return word.lower()
    return "-".join(part[:1].upper() + part[1:].lower() for part in word.split("-"))


def tidy_title(title: str | None) -> str | None:
    """The title to publish: trimmed, without a closing full stop, and in title case if it came back in capitals."""
    if not title:
        return title
    t = " ".join(str(title).split()).rstrip(".")
    letters = [ch for ch in t if ch.isalpha()]
    if letters and sum(ch.isupper() for ch in letters) / len(letters) > 0.8:
        t = " ".join(_title_word(w, i == 0) for i, w in enumerate(t.split(" ")))
    return t


def final_summary(draft: dict, verification: dict) -> tuple[str | None, str | None]:
    """The summary to publish, and why it was replaced (None if it was not).

    An unverified summary is never published: after the last attempt it is rebuilt from the verified
    claims. Shared by the quick brief and the Investigator so both publish steps follow the same rule."""
    if verification.get("summary", {}).get("verdict") != "rejected":
        return draft.get("summary"), None
    verified = [x for x in verification.get("claims", []) if x["verdict"] == "verified"]
    rebuilt = " ".join(x["text"] for x in verified[:2]) or "No claim could be verified against the cited evidence."
    return rebuilt, verification["summary"]["reason"]


def verifier_agent(state: BriefState) -> BriefState:
    ev = state["evidence"]
    claims = state["draft"].get("claims", [])
    checked = []
    for i, cl in enumerate(claims):
        cites = [x.strip() for x in cl.get("citations", []) if isinstance(x, str)]
        # also accept IDs written inline in the text
        cites += [f"{a}-{b}" for a, b in ID_RE.findall(cl.get("text", "")) if f"{a}-{b}" not in cites]
        unknown = [x for x in cites if x not in ev]
        if not cites:
            checked.append({**cl, "index": i, "verdict": "rejected", "reason": "no citation"})
        elif unknown:
            checked.append({**cl, "index": i, "verdict": "rejected", "reason": f"unknown evidence IDs {unknown}"})
        else:
            checked.append({**cl, "citations": cites, "index": i, "verdict": "pending", "reason": ""})

    pending = [c for c in checked if c["verdict"] == "pending"]
    summary = (state["draft"].get("summary") or "").strip()
    summary_check = {"verdict": "unchecked", "reason": ""}
    if pending and llm.active_provider() != "offline":
        # the whole record (dates, status, makes), not only its text, so facts outside the text can be checked
        items = [{"index": c["index"], "claim": c["text"],
                  "evidence": {x: _verifier_record(ev[x]) for x in c["citations"]}} for c in pending]
        # the summary is published too, so it is checked against everything the claims cite
        if summary:
            cited = sorted({x for c in pending for x in c["citations"]})
            items.append({"index": len(claims), "claim": summary,
                          "evidence": {x: _verifier_record(ev[x]) for x in cited}})
        payload = {"alert": failure_context(state), "claims": items}
        try:
            res = llm.chat_json(VERIFY_SYSTEM, json.dumps(payload, default=str), role="verify")
            verdicts = {r["index"]: r for r in res.get("results", [])}
        except Exception as e:  # verifier must fail closed
            log.warning("LLM verification failed (%s); rejecting unverified claims", e)
            verdicts = {}
        for c in pending:
            verdict, reason, off_topic = _judge(verdicts.get(c["index"]))
            c.update(verdict=verdict, reason=reason, off_topic=off_topic)
        if summary:
            verdict, reason, _ = _judge(verdicts.get(len(claims)))
            summary_check = {"verdict": verdict, "reason": reason}
    else:
        for c in pending:
            c.update(verdict="verified", reason="citations resolve to warehouse records")

    rejected = [c for c in checked if c["verdict"] == "rejected"]
    rate = len(rejected) / max(len(checked), 1)
    feedback = "\n".join(f"- claim {c['index']}: {c['reason']}" for c in rejected)
    if summary_check["verdict"] == "rejected":
        feedback += ("\n" if feedback else "") + f"- summary: {summary_check['reason']}"
    off_topic = sum(bool(c.get("off_topic")) for c in checked)
    note = (f" ({off_topic} off-topic)" if off_topic else "") + \
           (", summary rejected" if summary_check["verdict"] == "rejected" else "")
    return {"verification": {"claims": checked, "reject_rate": rate, "summary": summary_check,
                             "off_topic": off_topic},
            "feedback": feedback,
            "trace": _log(state, f"verifier_agent: {len(checked) - len(rejected)} verified, "
                                 f"{len(rejected)} rejected{note}")}


def route_after_verify(state: BriefState) -> str:
    v = state["verification"]
    needs_retry = (v["reject_rate"] > MAX_REJECT_RATE
                   or v.get("summary", {}).get("verdict") == "rejected")
    if needs_retry and state.get("attempts", 0) < MAX_ATTEMPTS:
        return "retry"
    return "publish"


def publish(state: BriefState) -> BriefState:
    d, v, c = state["draft"], state["verification"], state["cluster"]
    verified = [x for x in v["claims"] if x["verdict"] == "verified"]
    summary, summary_replaced = final_summary(d, v)
    brief = {
        "run_id": state.get("run_id"),
        "cluster_id": state["cluster_id"],
        "vehicle": f"{c['min_model_year']}-{c['max_model_year']} {c['make']} {c['model']}",
        "status": c["status"],
        "title": tidy_title(d.get("title")), "risk_level": d.get("risk_level"), "summary": summary,
        "summary_replaced": summary_replaced,
        "claims": [{"text": x["text"], "citations": x["citations"]} for x in verified],
        "rejected_claims": [{"text": x["text"], "reason": x["reason"]} for x in v["claims"] if x["verdict"] == "rejected"],
        **dict(zip(("recommended_action", "recommended_action_replaced"), safe_action(d.get("recommended_action")))),
        "evidence": state["evidence"],
        "citation_coverage": 1.0 if verified else 0.0,  # by construction every published claim is cited & verified
        "generated_by": state.get("draft_model") or llm.model_name("draft"),
        "verified_by": llm.model_name("verify") if llm.active_provider() != "offline" else "rules",
        "attempts": state.get("attempts"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trace": state.get("trace", []) + ["publish: brief saved"],
    }
    q.save_brief(state["cluster_id"], brief)
    return {"brief": brief}


def _step_input(name: str, state: BriefState) -> dict:
    c = state.get("cluster") or {}
    if name == "signal_agent":
        return {"cluster_id": state.get("cluster_id")}
    if name == "retrieval_agent":
        return {k: c.get(k) for k in ("make", "model", "min_model_year", "max_model_year")}
    if name == "drafting_agent":
        return {"attempt": state.get("attempts", 0) + 1, "evidence_items": len(state.get("evidence", {})),
                "has_feedback": bool(state.get("feedback"))}
    if name == "verifier_agent":
        return {"claims": len((state.get("draft") or {}).get("claims", []))}
    return {}


def _logged(name: str, fn):
    """Wrap a graph node so each call becomes one row in ML.AGENT_RUNS (time, tokens, outcome)."""
    @functools.wraps(fn)
    def run(state: BriefState) -> BriefState:
        run_id = state.get("run_id") or "unlogged"
        llm.take_usage()
        t0 = time.perf_counter()
        try:
            out = fn(state)
        except Exception as e:
            tin, tout = llm.take_usage()
            tool = llm.last_model() if tin else "warehouse"
            runlog.log_step(run_id, name, tool=tool, input=_step_input(name, state), tokens_in=tin,
                            tokens_out=tout, seconds=time.perf_counter() - t0, status="error", error=repr(e))
            raise
        tin, tout = llm.take_usage()
        tool = "warehouse"
        if name == "drafting_agent":
            tool = out.get("draft_model") or "template"
        elif name == "verifier_agent":
            tool = llm.last_model() if tin else "rules"
        trace = out.get("trace") or []
        summary = trace[-1] if trace else ("brief saved" if name == "publish" else "")
        status = "ok"
        if name == "verifier_agent":
            v = out.get("verification", {})
            if (any(c["verdict"] == "rejected" for c in v.get("claims", []))
                    or v.get("summary", {}).get("verdict") == "rejected"):
                status = "retry" if route_after_verify({**state, **out}) == "retry" else "rejected_claims"
        runlog.log_step(run_id, name, tool=tool, input=_step_input(name, state), output_summary=summary,
                        tokens_in=tin, tokens_out=tout, seconds=time.perf_counter() - t0, status=status)
        return out
    return run


def build_graph():
    g = StateGraph(BriefState)
    g.add_node("signal_agent", _logged("signal_agent", signal_agent))
    g.add_node("retrieval_agent", _logged("retrieval_agent", retrieval_agent))
    g.add_node("drafting_agent", _logged("drafting_agent", drafting_agent))
    g.add_node("verifier_agent", _logged("verifier_agent", verifier_agent))
    g.add_node("publish", _logged("publish", publish))
    g.set_entry_point("signal_agent")
    g.add_edge("signal_agent", "retrieval_agent")
    g.add_edge("retrieval_agent", "drafting_agent")
    g.add_edge("drafting_agent", "verifier_agent")
    g.add_conditional_edges("verifier_agent", route_after_verify, {"retry": "drafting_agent", "publish": "publish"})
    g.add_edge("publish", END)
    return g.compile()


_GRAPH = None


def generate_brief(cluster_id: str) -> dict:
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    return _GRAPH.invoke({"cluster_id": cluster_id, "run_id": runlog.new_run_id("brief")})["brief"]


def generate_top_briefs(n: int = 5) -> list[str]:
    ids = q.list_alerts("EMERGING", limit=n).cluster_id.tolist()
    for cid in ids:
        try:
            generate_brief(cid)
        except Exception as e:
            log.exception("brief failed for %s: %s", cid, e)
    return ids


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(sys.argv) > 1:
        print(json.dumps(generate_brief(sys.argv[1]), indent=2, default=str)[:4000])
    else:
        print(generate_top_briefs())
