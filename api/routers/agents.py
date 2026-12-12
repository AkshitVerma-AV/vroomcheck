"""The agents and the human review step: briefs, runs, investigations, the Supervisor and Ask Vroomcheck.

Slow work (an investigation, a Supervisor batch, a send-back) runs as a background job: the POST answers
202 with a job id at once, and GET /jobs/{job_id} reports progress and the result. Every endpoint that
spends LLM credit is rate-limited per API key (api/security.py).
"""
from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from api.backend import call, guard
from api.jobs import Busy, store
from api.security import ask_limit, require_api_key, runs_limit
from api.serialize import jsonable
from vroomcheck import config
from vroomcheck.agents import ask as asker
from vroomcheck.agents import graph, investigator, llm, review, supervisor
from vroomcheck.services import queries as q

router = APIRouter(tags=["agents"], dependencies=[Depends(require_api_key)])
APP_DIR = Path(__file__).resolve().parents[2] / "app"
ROLES = ("plan", "draft", "verify")


# ------------------------------------------------------------------ request bodies
class Decision(str, Enum):
    approve = "approve"
    reject = "reject"
    send_back = "send_back"


class ReviewIn(BaseModel):
    run_id: str = Field(max_length=120, description="The agent run whose brief is being reviewed")
    cluster_id: str = Field(max_length=120)
    decision: Decision
    reviewer: str = Field(min_length=1, max_length=60, description="Who decides (until the API has logins)")
    comment: str = Field("", max_length=1000, description="Required to reject or send back")


class InvestigationIn(BaseModel):
    cluster_id: str = Field(max_length=120)
    mode: Literal["investigator", "quick_brief"] = "investigator"


class SupervisorIn(BaseModel):
    batch: int = Field(config.SUPERVISOR_BATCH, ge=1, le=10, description="Alerts to investigate now")


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class RerunIn(BaseModel):
    sql: str = Field(min_length=6, max_length=5000)


# ------------------------------------------------------------------ helpers
def _accepted(job: dict, joined: bool = False) -> JSONResponse:
    return JSONResponse({**job, "joined": joined}, status_code=status.HTTP_202_ACCEPTED,
                        headers={"Location": f"/jobs/{job['job_id']}"})


def _submit(kind: str, params: dict, fn, summarise, lock_key: str | None = None) -> JSONResponse:
    try:
        return _accepted(store.submit(kind, params, fn, summarise, lock_key=lock_key))
    except Busy as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))


def _brief_summary(brief: dict) -> dict:
    """What a client needs after a run: the brief without its (large) evidence pack."""
    return jsonable({k: v for k, v in (brief or {}).items() if k != "evidence"})


def _known_alert(cluster_id: str) -> None:
    if not call(q.get_cluster, cluster_id):
        raise HTTPException(404, f"No alert {cluster_id}.")


def _review_status(brief: dict) -> dict:
    rev = call(q.latest_review, brief["run_id"]) if brief.get("run_id") else None
    if not rev:
        return {"status": "waiting", "published": False}
    return {"status": rev["decision"], "published": rev["decision"] == "approved", "reviewer": rev.get("reviewer"),
            "comment": rev.get("comment"), "reviewed_at": rev.get("reviewed_at")}


# ------------------------------------------------------------------ briefs and runs
@router.get("/briefs/{cluster_id}", summary="The latest brief for an alert, with its review status")
def brief(cluster_id: str = PathParam(max_length=120), evidence: bool = False):
    b = call(q.load_brief, cluster_id)
    if not b:
        raise HTTPException(404, f"No brief yet for {cluster_id}.")
    if not evidence:
        b.pop("evidence", None)
    return {**b, "review": _review_status(b)}


@router.get("/runs", summary="Past agent runs for one alert, newest first")
def runs(cluster_id: str = Query(..., max_length=120), limit: int = Query(20, ge=1, le=100)):
    return call(q.list_runs, cluster_id, limit)


@router.get("/runs/{run_id}/steps", summary="Every logged step of one agent run")
def run_steps(run_id: str = PathParam(max_length=120)):
    return call(q.run_steps, run_id)


@router.get("/runs/{run_id}/brief", summary="The brief one run produced")
def run_brief(run_id: str = PathParam(max_length=120)):
    b = call(q.load_run_brief, run_id)
    if not b:
        raise HTTPException(404, f"No brief kept for run {run_id}.")
    return b


@router.get("/demo-run", summary="The saved demo investigation (app/demo_run.json), for the replay")
def demo_run():
    try:
        return json.loads((APP_DIR / "demo_run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(404, "No saved demo run (scripts/save_demo_run.py creates it).")


# ------------------------------------------------------------------ human review
@router.get("/reviews/queue", summary="The newest brief per alert with its review status")
def review_queue(limit: int = Query(30, ge=1, le=200), waiting_only: bool = False):
    rows = call(q.review_queue, limit)
    return [r for r in rows if r.get("review_status") == "waiting"] if waiting_only else rows


@router.get("/reviews/history", summary="Every review decision, newest first")
def review_history(limit: int = Query(50, ge=1, le=500)):
    return call(q.review_history, limit)


@router.post("/reviews", summary="Approve, reject or send back a brief",
             responses={202: {"description": "send_back: a new investigation was queued as a job"}})
def decide(body: ReviewIn, key_id: str = Depends(require_api_key)):
    reviewer = " ".join(body.reviewer.split())
    if not reviewer:
        raise HTTPException(422, "Enter your name before deciding.")
    if body.decision.value in review.NEEDS_COMMENT and len(body.comment.strip()) < review.MIN_COMMENT:
        raise HTTPException(422, "Say why: a reason is required to reject a brief or send it back.")

    def run():
        with guard():
            return review.decide(body.run_id, body.cluster_id, body.decision.value, reviewer, body.comment)

    if body.decision == Decision.send_back:      # runs the Investigator again: paid, slow, so a limited job
        runs_limit.hit(key_id)
        return _submit("send_back", body.model_dump(), run, _review_summary, lock_key=body.cluster_id)
    try:
        return _review_summary(run())
    except review.ReviewError as e:
        raise HTTPException(422, str(e))


def _review_summary(rec: dict) -> dict:
    rec = jsonable(rec)
    rec["status_label"] = review.status_label(rec.get("decision"))
    return rec


# ------------------------------------------------------------------ investigations and the Supervisor
@router.post("/investigations", status_code=202, summary="Investigate one alert (a background job)",
             description="If this alert is already being investigated, the answer is that run's job "
                         "(`joined: true`) instead of a second, paid run; joining does not count toward the limit.")
def investigate(body: InvestigationIn, key_id: str = Depends(require_api_key)):
    _known_alert(body.cluster_id)

    def run():
        with guard():
            if body.mode == "quick_brief":
                return graph.generate_brief(body.cluster_id)
            return investigator.investigate(body.cluster_id)

    job, joined = store.submit_or_join(body.mode, body.model_dump(), run, _brief_summary, lock_key=body.cluster_id,
                                       before_new=lambda: runs_limit.hit(key_id))
    return _accepted(job, joined)


@router.get("/supervisor/plan", summary="What the Supervisor would investigate next, and today's cap")
def supervisor_plan(batch: int = Query(config.SUPERVISOR_BATCH, ge=1, le=10), show: int = Query(10, ge=1, le=100)):
    with guard():
        alerts = q.list_alerts("EMERGING", None, 500)
        ranked = supervisor.rank_alerts(alerts, q.latest_brief_times())
        done_today = q.investigations_today()
    picks, cap_note = supervisor.choose(ranked, batch, done_today)
    return jsonable({"ranked": ranked[:show], "picks": picks, "cap_note": cap_note, "done_today": done_today,
                     "daily_limit": config.SUPERVISOR_DAILY_INVESTIGATIONS, "batch": batch,
                     "fresh_days": config.SUPERVISOR_FRESH_DAYS})


@router.get("/supervisor/status", summary="Investigations run today and when each alert last got a brief")
def supervisor_status():
    with guard():
        done_today = q.investigations_today()
        times = q.latest_brief_times()
    return jsonable({"done_today": done_today, "daily_limit": config.SUPERVISOR_DAILY_INVESTIGATIONS,
                     "batch": config.SUPERVISOR_BATCH, "fresh_days": config.SUPERVISOR_FRESH_DAYS,
                     "latest_brief_times": times})


@router.post("/supervisor/runs", status_code=202, summary="Let the Supervisor investigate the next alerts (a job)",
             description="If a Supervisor run is already going, the answer is that run's job (`joined: true`).")
def supervisor_run(body: SupervisorIn, key_id: str = Depends(require_api_key)):
    def run():
        with guard():
            return supervisor.supervise(body.batch)

    def summarise(rep: dict) -> dict:
        return jsonable({k: rep.get(k) for k in ("run_id", "picks", "results", "cap_note", "notes")})

    job, joined = store.submit_or_join("supervisor", body.model_dump(), run, summarise, lock_key="supervisor",
                                       before_new=lambda: runs_limit.hit(key_id))
    return _accepted(job, joined)


# ------------------------------------------------------------------ jobs
@router.get("/jobs", summary="Recent background jobs on this server, newest first")
def jobs(limit: int = Query(20, ge=1, le=200)):
    return store.recent(limit)


@router.get("/jobs/{job_id}", summary="One job: queued, running, succeeded (with its result) or failed")
def job(job_id: str = PathParam(max_length=40)):
    j = store.get(job_id)
    if not j:
        raise HTTPException(404, f"No job {job_id} on this server (jobs are forgotten on a restart).")
    return j


# ------------------------------------------------------------------ Ask Vroomcheck
@router.post("/ask", summary="Answer a plain-English question with one guarded, read-only SQL query")
def ask(body: AskIn, _: str = Depends(ask_limit)):
    if llm.active_provider() == "offline":
        raise HTTPException(503, asker.NO_KEY_MESSAGE)
    return call(asker.ask, body.question.strip())


@router.get("/ask/recent", summary="Recent Ask Vroomcheck questions and answers")
def ask_recent(limit: int = Query(10, ge=1, le=50)):
    return call(asker.recent_runs, limit)


@router.post("/ask/rerun", summary="Run a logged Ask query again (same guardrails, no LLM)")
def ask_rerun(body: RerunIn):
    try:
        columns, rows = call(asker.rerun_sql, body.sql)
    except asker.GuardrailError as e:
        raise HTTPException(422, f"Refused by the guardrails: {e}")
    return {"columns": columns, "rows": rows}


# ------------------------------------------------------------------ settings the dashboard shows
@router.get("/meta", summary="Backend, LLM models per role and the Supervisor's limits (no keys)")
def meta():
    return {"backend": config.BACKEND, "llm_provider": llm.active_provider(),
            "models": {r: [f"{p}:{m}" for p, m in llm.candidates(r)] for r in ROLES},
            "supervisor": {"batch": config.SUPERVISOR_BATCH, "daily_limit": config.SUPERVISOR_DAILY_INVESTIGATIONS,
                           "fresh_days": config.SUPERVISOR_FRESH_DAYS}}
