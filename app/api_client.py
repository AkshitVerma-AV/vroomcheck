"""Where the dashboard gets its data and runs its agents: the Vroomcheck API, or the backend code directly.

    VROOMCHECK_API_URL set    every call goes to the FastAPI backend (api/) over HTTPS with VROOMCHECK_API_KEY;
                              investigations, Supervisor runs and send-backs run there as jobs and are polled
    VROOMCHECK_API_URL unset  the dashboard calls vroomcheck.* in-process, exactly as before

Both settings come from the environment or, on Streamlit Community Cloud, from st.secrets. The objects
exported here (q, ui, llm, sup, asker and the review/agent functions) have the same names, arguments and
return types as the modules the dashboard used to import, so the pages do not change.
"""
from __future__ import annotations

import logging
import os
import re
import time
from types import SimpleNamespace
from urllib.parse import quote

import pandas as pd

from vroomcheck.agents import supervisor as _supervisor
from vroomcheck.agents.ask import NO_KEY_MESSAGE, GuardrailError
from vroomcheck.agents.llm import hit_ai_limit
from vroomcheck.agents.review import ReviewError, status_label

JOB_TIMEOUT_SECONDS = 15 * 60
POLL_SECONDS = 3

# columns the pages read, so an empty result still has them; and the ones that hold timestamps
ALERT_COLS = ["cluster_id", "make", "model", "min_model_year", "max_model_year", "size", "top_component", "top_system",
              "keywords", "n_crash", "n_fire", "n_injured", "n_deaths", "harm_rate", "first_spike_month",
              "last_spike_month", "recent_max_ratio", "last_3m", "p_indicator_now", "paper_elevated_recently",
              "affected_model_years", "detector", "matched_campno", "matched_recall_date", "recall_match_score",
              "match_method", "is_active", "status", "priority"]
QUEUE_COLS = ["run_id", "cluster_id", "saved_at", "review_status", "review_comment", "reviewer", "reviewed_at",
              "follow_up_run_id", "title", "risk_level", "vehicle", "agent", "summary", "recommended_action", "claims",
              "verified", "rejected", "generated_by", "requested_by", "guidance"]
HISTORY_COLS = ["reviewed_at", "reviewer", "decision", "cluster_id", "run_id", "comment", "follow_up_run_id"]
RUNS_COLS = ["run_id", "started_at", "steps", "tokens", "seconds"]
STEP_COLS = ["step", "agent", "tool", "input", "output_summary", "tokens_in", "tokens_out", "seconds", "status", "error",
             "created_at"]
SEARCH_COLS = ["odino", "make", "model", "model_year", "received_date", "primary_component", "narrative", "similarity",
               "cluster_id"]
RECALL_COLS = ["campno", "recall_date", "component_tops", "defect_summary", "consequence_summary", "remedy_summary",
               "do_not_drive", "park_outside"]
PATTERN_COLS = ["cluster_id", "status", "top_component", "keywords", "size", "n_crash", "n_fire", "n_injured",
                "first_spike_month", "last_spike_month", "priority"]
COMPONENT_COLS = ["component", "complaints", "crashes", "fires", "injured"]
DATE_COLS = {"first_spike_month", "last_spike_month", "saved_at", "reviewed_at", "started_at", "created_at"}


class ApiError(RuntimeError):
    """The API refused a call or could not be reached; the message says why."""

    def __init__(self, status: int, detail):
        self.status, self.detail = status, detail
        super().__init__(detail if isinstance(detail, str) else f"Vroomcheck API error {status}: {detail}")


log = logging.getLogger(__name__)
AI_LIMIT_MESSAGE = ("The AI service's usage limit was reached during this run, so the brief was finished from a "
                    "template instead of by the AI. Try again in a few minutes for a full AI brief.")
WHAT = {"investigation": ("investigation", "investigations and Supervisor runs"),
        "supervisor": ("Supervisor run", "investigations and Supervisor runs"),
        "send_back": ("new investigation", "investigations and Supervisor runs"),
        "decision": ("decision", "decisions"),
        "question": ("question", "questions")}


def explain(e: Exception, what: str = "investigation") -> tuple[str, str]:
    """A plain sentence for the person who clicked, and whether it is a "warning" (wait or retry) or an "error".
    No traceback and no internals: the details stay in the server log."""
    one, many = WHAT.get(what, (what, what + "s"))
    if not isinstance(e, ApiError):           # direct mode (no API): the backend raised
        log.exception("%s failed", one)
        if type(e).__name__ == "LLMUnavailable":
            return "error", (f"The AI service has reached its usage limit or is unavailable right now, so the {one} "
                             "could not finish. Try again in a few minutes.")
        return "error", f"The {one} could not finish. Try again in a few minutes."
    detail = e.detail if isinstance(e.detail, str) else ""
    if e.status == 429:
        m = re.search(r"Try again in (\d+) min", detail)
        when = f"Try again in {m.group(1)} min." if m else "Try again later."
        return "warning", f"The hourly limit for {many} is used up (it is shared by everyone using Vroomcheck). {when}"
    if e.status == 409:
        return "warning", detail or "This alert is already being investigated; try again when that run finishes."
    if e.status == 504:
        return "warning", (f"The {one} is taking longer than usual and is still running. "
                           "Its brief will appear in Review when it finishes.")
    if e.status == 500 and ("no model could answer" in detail or "LLMUnavailable" in detail):
        return "error", (f"The AI service has reached its usage limit or is unavailable right now, so the {one} "
                         "could not finish. Try again in a few minutes.")
    if e.status == 500:
        ref = re.search(r"\(id ([0-9a-f]+)\)", detail)
        return "error", (f"The {one} could not finish" + (f" (error id {ref.group(1)})" if ref else "")
                         + ". Try again in a few minutes.")
    if e.status == 503 and "LLM key" in detail:
        return "error", detail
    if e.status in (0, 502, 503):
        return "warning", ("The Vroomcheck service is not answering right now. It may be waking up, which takes about "
                           "a minute. Try again shortly.")
    if e.status == 401:
        return "error", ("The dashboard could not sign in to the Vroomcheck service (its API key was not accepted). "
                         "An admin needs to check VROOMCHECK_API_KEY.")
    if e.status in (404, 422) and detail:
        return "error", detail
    return "error", f"The {one} could not be started. Try again in a few minutes."


def _setting(name: str) -> str:
    value = os.getenv(name, "")
    if not value:
        try:
            import streamlit as st
            value = str(st.secrets.get(name, "") or "")
        except Exception:  # noqa: BLE001  (no secrets file: running locally without the API)
            value = ""
    return value.strip()


def frame(rows, columns: list[str]) -> pd.DataFrame:
    """JSON records back into the DataFrame the pages expect: same columns, timestamps as Timestamps."""
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
    for c in DATE_COLS & set(df.columns):
        ts = pd.to_datetime(df[c], errors="coerce")
        df[c] = ts.dt.tz_localize(None) if getattr(ts.dt, "tz", None) is not None else ts
    return df


class Api:
    """A thin HTTP client for the Vroomcheck API. `http` is an httpx.Client (or FastAPI's TestClient in tests)."""

    def __init__(self, http, key: str):
        self.http, self.headers = http, {"X-API-Key": key}
        self._meta: tuple[float, dict] | None = None
        self._status: tuple[float, dict] | None = None

    # ---------------------------------------------------------------- HTTP
    def request(self, method: str, path: str, ok=(200,), **kw):
        try:
            r = self.http.request(method, path, headers=self.headers, **kw)
        except Exception as e:                 # network error, DNS, timeout
            raise ApiError(0, f"Could not reach the Vroomcheck API: {e}") from e
        try:
            body = r.json()
        except ValueError:
            body = r.text
        if r.status_code not in ok:
            raise ApiError(r.status_code, body.get("detail", body) if isinstance(body, dict) else body)
        return r.status_code, body

    def get(self, path: str, **params):
        return self.request("GET", path, params={k: v for k, v in params.items() if v is not None})[1]

    def get_or_none(self, path: str, **params):
        try:
            return self.get(path, **params)
        except ApiError as e:
            if e.status == 404:
                return None
            raise

    def post(self, path: str, body: dict, ok=(200,)):
        return self.request("POST", path, ok=ok, json=body)

    def wait(self, job: dict, timeout: float = JOB_TIMEOUT_SECONDS) -> dict:
        """Poll a background job until it finishes; return its result or raise with its error."""
        end = time.monotonic() + timeout
        while True:
            if job["status"] == "succeeded":
                self._status = None            # a new brief: today's count and brief times have moved
                return job["result"]
            if job["status"] == "failed":
                raise ApiError(500, f"The {job['kind'].replace('_', ' ')} failed: {job.get('error') or 'unknown error'}")
            if time.monotonic() > end:
                raise ApiError(504, f"The {job['kind'].replace('_', ' ')} is still running after {timeout / 60:.0f} "
                                    f"minutes (job {job['job_id']}); its brief will appear when it finishes.")
            time.sleep(POLL_SECONDS)
            job = self.get(f"/jobs/{job['job_id']}")

    def meta(self) -> dict:
        if not self._meta or time.monotonic() - self._meta[0] > 60:
            self._meta = (time.monotonic(), self.get("/meta"))
        return self._meta[1]

    def supervisor_status(self) -> dict:
        """Investigations today and each alert's latest brief time; one call serves both, a page load reads both."""
        if not self._status or time.monotonic() - self._status[0] > 5:
            self._status = (time.monotonic(), self.get("/supervisor/status"))
        return self._status[1]

    def latest_brief_times(self) -> dict:
        times = {cid: pd.Timestamp(t) for cid, t in self.supervisor_status()["latest_brief_times"].items() if t}
        return {cid: t.tz_localize(None) if t.tzinfo else t for cid, t in times.items()}

    # ---------------------------------------------------------------- the dashboard's functions
    def namespaces(self) -> dict:
        p = quote
        q = SimpleNamespace(
            list_alerts=lambda status="EMERGING", make=None, limit=50: frame(
                self.get("/alerts", status=status or "ALL", make=make, limit=limit), ALERT_COLS),
            review_queue=lambda limit=30: frame(self.get("/reviews/queue", limit=limit), QUEUE_COLS),
            review_history=lambda limit=50: frame(self.get("/reviews/history", limit=limit), HISTORY_COLS),
            list_runs=lambda cluster_id, limit=20: frame(self.get("/runs", cluster_id=cluster_id, limit=limit), RUNS_COLS),
            run_steps=lambda run_id: frame(self.get(f"/runs/{p(run_id, safe='')}/steps"), STEP_COLS),
            load_run_brief=lambda run_id: self.get_or_none(f"/runs/{p(run_id, safe='')}/brief"),
            load_brief=self._load_brief,
            search_complaints=lambda query, make=None, model=None, k=10: frame(
                self.get("/search", q=query, make=make, model=model, k=k), SEARCH_COLS),
            vin_check=self._vin_check,
            investigations_today=lambda: self.supervisor_status()["done_today"],
            latest_brief_times=self.latest_brief_times,
        )
        ui = SimpleNamespace(
            overview=lambda: self.get("/overview"),
            vehicles=lambda: self.get("/vehicles"),
            vehicle=lambda make, model: self.get_or_none(f"/vehicles/{p(make, safe='')}/{p(model, safe='')}"),
            cluster=lambda cluster_id: self.get_or_none(f"/clusters/{p(cluster_id, safe='')}"),
            proof=lambda: self.get("/proof"),
        )
        llm = SimpleNamespace(
            active_provider=lambda: self.meta()["llm_provider"],
            candidates=lambda role: [tuple(m.split(":", 1)) for m in self.meta()["models"].get(role, [])],
        )
        sup = SimpleNamespace(rank_alerts=_supervisor.rank_alerts, choose=_supervisor.choose,
                              supervise=lambda batch=None: self.wait(self.post(
                                  "/supervisor/runs", {} if batch is None else {"batch": int(batch)}, ok=(202,))[1]))
        asker = SimpleNamespace(ask=lambda question: self.post("/ask", {"question": question})[1],
                                recent_runs=lambda limit=10: self.get("/ask/recent", limit=limit),
                                rerun_sql=self._rerun_sql, NO_KEY_MESSAGE=NO_KEY_MESSAGE, GuardrailError=GuardrailError)
        return {"q": q, "ui": ui, "llm": llm, "sup": sup, "asker": asker, "decide": self.decide,
                "investigate": lambda cluster_id: self._investigation(cluster_id, "investigator"),
                "generate_brief": lambda cluster_id: self._investigation(cluster_id, "quick_brief")}

    def _load_brief(self, cluster_id: str):
        b = self.get_or_none(f"/briefs/{quote(cluster_id, safe='')}", evidence="true")
        if b:
            b.pop("review", None)              # the API adds the review status; the old function did not
        return b

    def _vin_check(self, vin: str) -> dict:
        try:
            r = self.get(f"/vin/{quote(vin, safe='')}")
        except ApiError as e:
            if e.status == 404 and isinstance(e.detail, dict):
                return e.detail                # {"error", "vehicle"}: NHTSA could not decode it
            raise
        return {**r, "recalls": frame(r.get("recalls"), RECALL_COLS),
                "unrecalled_patterns": frame(r.get("unrecalled_patterns"), PATTERN_COLS),
                "complaints_by_component": frame(r.get("complaints_by_component"), COMPONENT_COLS)}

    def _rerun_sql(self, sql: str):
        try:
            body = self.post("/ask/rerun", {"sql": sql})[1]
        except ApiError as e:
            if e.status == 422:
                raise GuardrailError(str(e.detail)) from e
            raise
        return body["columns"], body["rows"]

    def _investigation(self, cluster_id: str, mode: str) -> dict:
        """Start an investigation, or join the one already running for this alert, and wait for its brief."""
        result = self.wait(self.post("/investigations", {"cluster_id": cluster_id, "mode": mode}, ok=(202,))[1])
        if "review_id" in result:                # joined an analyst's send-back: its new run is the follow-up
            return {**result, "run_id": result.get("follow_up_run_id"), "title": result.get("follow_up_title")}
        return result

    def decide(self, run_id: str, cluster_id: str, decision: str, reviewer: str, comment: str = "") -> dict:
        try:
            status, body = self.post("/reviews", {"run_id": run_id, "cluster_id": cluster_id, "decision": decision,
                                                  "reviewer": str(reviewer or ""), "comment": str(comment or "")},
                                     ok=(200, 202))
        except ApiError as e:
            if e.status == 422:                # bad input: the API says what is missing
                raise ReviewError(e.detail if isinstance(e.detail, str) else "check the reviewer name and comment") from e
            raise ReviewError(explain(e, "send_back" if decision == "send_back" else "decision")[1]) from e
        if status != 202:
            return body
        try:
            return self.wait(body)
        except ApiError as e:                  # the decision is saved; only the follow-up investigation is affected
            raise ReviewError("Your send-back was saved. " + explain(e, "send_back")[1]) from e


def connect(url: str, key: str, http=None) -> dict:
    """The API-backed namespaces. `http` lets tests pass FastAPI's TestClient instead of a real connection."""
    if http is None:
        import httpx
        http = httpx.Client(base_url=url.rstrip("/"), timeout=httpx.Timeout(120.0, connect=10.0))
    return Api(http, key).namespaces()


API_URL = _setting("VROOMCHECK_API_URL")
MODE = "api" if API_URL else "direct"

if MODE == "api":
    globals().update(connect(API_URL, _setting("VROOMCHECK_API_KEY")))
else:
    from vroomcheck.agents import ask as asker
    from vroomcheck.agents import llm
    from vroomcheck.agents import supervisor as sup
    from vroomcheck.agents.graph import generate_brief
    from vroomcheck.agents.investigator import investigate
    from vroomcheck.agents.review import decide
    from vroomcheck.services import queries as q
    from vroomcheck.services import ui_data as ui

__all__ = [
    "AI_LIMIT_MESSAGE",
    "MODE",
    "NO_KEY_MESSAGE",
    "ApiError",
    "GuardrailError",
    "ReviewError",
    "asker",
    "decide",
    "explain",
    "generate_brief",
    "hit_ai_limit",
    "investigate",
    "llm",
    "q",
    "status_label",
    "sup",
    "ui",
]
