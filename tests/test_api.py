"""The FastAPI backend: keys, JSON conversion, input checks, the review step, background jobs and rate limits.
Fakes stand in for Snowflake and the agents, so no warehouse, LLM or network call is made."""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api import security
from api.jobs import store
from api.main import app
from api.routers import agents as agents_router
from api.routers import data as data_router
from api.serialize import jsonable
from api.settings import settings

KEY = {"X-API-Key": "test-key"}


@pytest.fixture
def client(monkeypatch, no_real_agents):
    monkeypatch.setattr(settings, "api_keys", ["test-key"])
    monkeypatch.setattr(settings, "ask_per_hour", 30)
    monkeypatch.setattr(settings, "runs_per_hour", 6)
    security.ask_limit.reset()
    security.runs_limit.reset()
    # every alert exists unless a test says otherwise
    monkeypatch.setattr(data_router.q, "get_cluster", lambda cid: {"cluster_id": cid} if cid != "NOPE" else None)
    return TestClient(app)


def wait(job: dict) -> dict:
    return store.wait(job["job_id"], timeout=10)


# ------------------------------------------------------------------ keys
def test_health_needs_no_key(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["keys_configured"] is True


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_data_needs_the_right_key(client, headers):
    assert client.get("/overview", headers=headers).status_code == 401


def test_without_configured_keys_the_api_refuses_everything(client, monkeypatch):
    monkeypatch.setattr(settings, "api_keys", [])
    r = client.get("/overview", headers=KEY)
    assert r.status_code == 503 and "VROOMCHECK_API_KEYS" in r.json()["detail"]


# ------------------------------------------------------------------ JSON conversion
def test_jsonable_turns_pandas_and_numpy_into_plain_json():
    df = pd.DataFrame({"n": [np.int64(3), None], "t": [pd.Timestamp("2026-12-01"), pd.NaT], "x": [1.5, np.nan]})
    out = jsonable({"rows": df, "count": np.int64(7), "ratio": np.float32(0.5), "bad": float("inf"),
                    "when": pd.Timestamp("2026-12-08 10:00"), "ids": np.array([1, 2]), "nan": np.nan})
    assert out["rows"][0]["n"] == 3 and out["rows"][1]["n"] is None
    assert out["rows"][0]["t"].startswith("2026-12-01") and out["rows"][1]["t"] is None
    assert out["rows"][1]["x"] is None and out["bad"] is None and out["nan"] is None
    assert out["count"] == 7 and out["ratio"] == 0.5 and out["ids"] == [1, 2]
    assert out["when"].startswith("2026-12-08T10:00")


# ------------------------------------------------------------------ data endpoints
def test_alerts_pass_the_filters_and_return_rows(client, monkeypatch):
    seen = {}

    def fake(status, make, limit):
        seen.update(status=status, make=make, limit=limit)
        return pd.DataFrame({"cluster_id": ["HONDA__PROLOGUE__003"], "priority": [np.float64(9.5)],
                             "last_spike_month": [pd.Timestamp("2026-09-01")]})

    monkeypatch.setattr(data_router.q, "list_alerts", fake)
    r = client.get("/alerts?status=ALL&make=honda&limit=5", headers=KEY)
    assert r.status_code == 200 and seen == {"status": None, "make": "HONDA", "limit": 5}
    assert r.json()[0]["cluster_id"] == "HONDA__PROLOGUE__003" and r.json()[0]["priority"] == 9.5


@pytest.mark.parametrize("url", ["/alerts?status=MAYBE", "/alerts?limit=5000", "/search?q=hi", "/search?q=brakes&k=500"])
def test_bad_parameters_are_refused(client, url):
    assert client.get(url, headers=KEY).status_code == 422


def test_unknown_vehicle_is_404(client, monkeypatch):
    monkeypatch.setattr(data_router.ui, "vehicle", lambda make, model: None)
    assert client.get("/vehicles/ACME/ROCKET", headers=KEY).status_code == 404


def test_vin_check(client, monkeypatch):
    assert client.get("/vin/NOTAVIN", headers=KEY).status_code == 422
    monkeypatch.setattr(data_router.q, "vin_check", lambda vin: {
        "vehicle": {"make": "TESLA", "model": "MODEL Y", "year": 2023}, "live_recall_count": 1,
        "recalls": pd.DataFrame({"campno": ["23V001000"], "recall_date": [pd.Timestamp("2023-01-05")]}),
        "unrecalled_patterns": pd.DataFrame(), "complaints_by_component": pd.DataFrame()})
    r = client.get("/vin/7saygdee5pf123456", headers=KEY)
    assert r.status_code == 200
    assert r.json()["recalls"][0]["campno"] == "23V001000" and r.json()["unrecalled_patterns"] == []


def test_search_uppercases_filters(client, monkeypatch):
    seen = []
    monkeypatch.setattr(data_router.q, "search_complaints",
                        lambda text, make, model, k: seen.append((text, make, model, k)) or pd.DataFrame({"odino": [1]}))
    r = client.get("/search?q=car brakes by itself&make=chevrolet&k=3", headers=KEY)
    assert r.status_code == 200 and seen == [("car brakes by itself", "CHEVROLET", None, 3)]


def test_unexpected_errors_hide_details(client, monkeypatch):
    monkeypatch.setattr(data_router.ui, "overview", lambda: 1 / 0)
    r = TestClient(app, raise_server_exceptions=False).get("/overview", headers=KEY)
    assert r.status_code == 500 and "ZeroDivisionError" not in r.text and "id" in r.json()["detail"]


# ------------------------------------------------------------------ review step
@pytest.fixture
def decisions(monkeypatch):
    calls = []

    def fake_decide(run_id, cluster_id, decision, reviewer, comment=""):
        calls.append((run_id, cluster_id, decision, reviewer, comment))
        rec = {"review_id": "review-1", "run_id": run_id, "cluster_id": cluster_id,
               "decision": {"approve": "approved", "reject": "rejected", "send_back": "sent_back"}[decision],
               "reviewer": reviewer, "comment": comment or None, "follow_up_run_id": None}
        if decision == "send_back":
            rec["follow_up_run_id"] = "investigate-new"
        return rec

    monkeypatch.setattr(agents_router.review, "decide", fake_decide)
    return calls


def body(decision, comment=""):
    return {"run_id": "investigate-1", "cluster_id": "VOLKSWAGEN__ID-4__001", "decision": decision,
            "reviewer": "  Ethan   Gomes ", "comment": comment}


def test_approve_is_saved_at_once(client, decisions):
    r = client.post("/reviews", json=body("approve"), headers=KEY)
    assert r.status_code == 200 and r.json()["status_label"] == "approved and published"
    assert decisions == [("investigate-1", "VOLKSWAGEN__ID-4__001", "approve", "Ethan Gomes", "")]


def test_reject_needs_a_reason_before_anything_is_saved(client, decisions):
    r = client.post("/reviews", json=body("reject", "no"), headers=KEY)
    assert r.status_code == 422 and decisions == []


def test_send_back_runs_as_a_job(client, decisions):
    r = client.post("/reviews", json=body("send_back", "Cite the acceleration complaints, not braking bulletins."),
                    headers=KEY)
    assert r.status_code == 202 and r.headers["Location"] == f"/jobs/{r.json()['job_id']}"
    done = wait(r.json())
    assert done["status"] == "succeeded" and done["result"]["follow_up_run_id"] == "investigate-new"
    assert client.get(f"/jobs/{done['job_id']}", headers=KEY).json()["status"] == "succeeded"


# ------------------------------------------------------------------ investigations
def test_investigation_job_returns_the_brief_without_evidence(client, monkeypatch):
    monkeypatch.setattr(agents_router.investigator, "investigate",
                        lambda cid: {"run_id": "investigate-9", "cluster_id": cid, "title": "Loss of drive power",
                                     "evidence": {"big": "pack"}, "tokens": np.int64(30000)})
    r = client.post("/investigations", json={"cluster_id": "KIA__SOUL__002"}, headers=KEY)
    assert r.status_code == 202 and r.json()["kind"] == "investigator"
    done = wait(r.json())
    assert done["status"] == "succeeded" and done["result"]["run_id"] == "investigate-9"
    assert "evidence" not in done["result"] and done["result"]["tokens"] == 30000


def test_quick_brief_mode_uses_the_fixed_graph(client, monkeypatch):
    monkeypatch.setattr(agents_router.graph, "generate_brief", lambda cid: {"run_id": "brief-1", "cluster_id": cid})
    r = client.post("/investigations", json={"cluster_id": "KIA__SOUL__002", "mode": "quick_brief"}, headers=KEY)
    assert wait(r.json())["result"]["run_id"] == "brief-1"


def test_unknown_alert_is_404(client):
    assert client.post("/investigations", json={"cluster_id": "NOPE"}, headers=KEY).status_code == 404


def test_a_second_run_of_the_same_alert_joins_the_first(client, monkeypatch):
    calls, release = [], threading.Event()

    def slow(cid):
        calls.append(cid)
        release.wait(5)
        return {"run_id": "investigate-1", "cluster_id": cid}

    monkeypatch.setattr(agents_router.investigator, "investigate", slow)
    monkeypatch.setattr(settings, "runs_per_hour", 1)          # joining must not use up the limit
    first = client.post("/investigations", json={"cluster_id": "FORD__F-250__001"}, headers=KEY)
    second = client.post("/investigations", json={"cluster_id": "FORD__F-250__001"}, headers=KEY)
    release.set()
    assert first.status_code == second.status_code == 202
    assert first.json()["joined"] is False and second.json()["joined"] is True
    assert second.json()["job_id"] == first.json()["job_id"]
    assert wait(second.json())["result"]["run_id"] == "investigate-1" and calls == ["FORD__F-250__001"]


def test_after_a_run_finishes_a_new_click_starts_a_new_run(client, monkeypatch):
    monkeypatch.setattr(agents_router.investigator, "investigate", lambda cid: {"run_id": f"run-{len(store.recent(200))}"})
    first = wait(client.post("/investigations", json={"cluster_id": "KIA__EV6__001"}, headers=KEY).json())
    second = client.post("/investigations", json={"cluster_id": "KIA__EV6__001"}, headers=KEY).json()
    assert second["joined"] is False and second["job_id"] != first["job_id"]
    wait(second)


def test_a_send_back_is_refused_while_the_alert_is_being_investigated(client, monkeypatch, decisions):
    release = threading.Event()
    monkeypatch.setattr(agents_router.investigator, "investigate", lambda cid: release.wait(5) and {"run_id": "r"})
    job = client.post("/investigations", json={"cluster_id": "VOLKSWAGEN__ID-4__001"}, headers=KEY).json()
    r = client.post("/reviews", json=body("send_back", "Cite the acceleration complaints."), headers=KEY)
    release.set()
    assert r.status_code == 409 and "already being investigated" in r.json()["detail"] and decisions == []
    wait(job)


def test_a_second_supervisor_click_joins_the_running_batch(client, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(agents_router.supervisor, "supervise",
                        lambda batch: release.wait(5) and {"run_id": "supervise-1", "results": []})
    first = client.post("/supervisor/runs", json={"batch": 2}, headers=KEY).json()
    second = client.post("/supervisor/runs", json={"batch": 2}, headers=KEY).json()
    release.set()
    assert second["joined"] is True and second["job_id"] == first["job_id"]
    assert wait(first)["result"]["run_id"] == "supervise-1"


def test_a_failed_job_reports_the_error(client, monkeypatch):
    def boom(cid):
        raise RuntimeError("all LLM providers unavailable")

    monkeypatch.setattr(agents_router.investigator, "investigate", boom)
    done = wait(client.post("/investigations", json={"cluster_id": "JEEP__WRANGLER__004"}, headers=KEY).json())
    assert done["status"] == "failed" and "all LLM providers unavailable" in done["error"]


def test_agent_runs_are_rate_limited(client, monkeypatch):
    monkeypatch.setattr(settings, "runs_per_hour", 1)
    monkeypatch.setattr(agents_router.investigator, "investigate", lambda cid: {"run_id": "r"})
    assert client.post("/investigations", json={"cluster_id": "A__B__001"}, headers=KEY).status_code == 202
    r = client.post("/investigations", json={"cluster_id": "A__B__002"}, headers=KEY)
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_unknown_job_is_404(client):
    assert client.get("/jobs/job-doesnotexist", headers=KEY).status_code == 404


# ------------------------------------------------------------------ Supervisor
def test_supervisor_plan_respects_the_daily_cap(client, monkeypatch):
    alerts = pd.DataFrame({"cluster_id": ["A__B__001", "C__D__002"], "make": ["A", "C"], "model": ["B", "D"],
                           "min_model_year": [2020, 2021], "max_model_year": [2022, 2023], "size": [40, 30],
                           "top_component": ["AIR BAGS", "STEERING"], "priority": [5.0, 4.0], "n_deaths": [1, 0],
                           "n_fire": [0, 0], "n_injured": [2, 0], "n_crash": [3, 0], "keywords": ["x", "y"],
                           "last_spike_month": [pd.Timestamp("2026-10-01")] * 2})
    monkeypatch.setattr(agents_router.q, "list_alerts", lambda status, make, limit: alerts)
    monkeypatch.setattr(agents_router.q, "latest_brief_times", dict)
    monkeypatch.setattr(agents_router.q, "investigations_today", lambda: 4)
    monkeypatch.setattr(agents_router.config, "SUPERVISOR_DAILY_INVESTIGATIONS", 5)
    r = client.get("/supervisor/plan?batch=3", headers=KEY).json()
    assert [p["cluster_id"] for p in r["picks"]] == ["A__B__001"] and "only 1" in r["cap_note"]
    assert r["ranked"][0]["rank"] == 1 and r["done_today"] == 4


# ------------------------------------------------------------------ Ask Vroomcheck
def test_ask_without_an_llm_key_says_so(client, monkeypatch):
    monkeypatch.setattr(agents_router.llm, "active_provider", lambda: "offline")
    r = client.post("/ask", json={"question": "How many emerging alerts are there?"}, headers=KEY)
    assert r.status_code == 503 and "LLM key" in r.json()["detail"]


def test_ask_answers_and_is_rate_limited(client, monkeypatch):
    monkeypatch.setattr(settings, "ask_per_hour", 1)
    monkeypatch.setattr(agents_router.llm, "active_provider", lambda: "openai")
    monkeypatch.setattr(agents_router.asker, "ask", lambda question: {
        "answer": "There are 92.", "status": "answered", "sql": "select count(*) from ml.alerts",
        "columns": ["n"], "rows": [[np.int64(92)]], "run_id": "ask-1", "attempts": 1})
    r = client.post("/ask", json={"question": "How many emerging alerts are there?"}, headers=KEY)
    assert r.status_code == 200 and r.json()["rows"] == [[92]]
    assert client.post("/ask", json={"question": "And recalled ones?"}, headers=KEY).status_code == 429


def test_rerun_refuses_sql_the_guardrails_reject(client, monkeypatch):
    def refuse(sql):
        raise agents_router.asker.GuardrailError("only SELECT statements may run")

    monkeypatch.setattr(agents_router.asker, "rerun_sql", refuse)
    r = client.post("/ask/rerun", json={"sql": "drop table ml.alerts"}, headers=KEY)
    assert r.status_code == 422 and "guardrails" in r.json()["detail"]


def test_meta_lists_models_but_never_keys(client, monkeypatch):
    monkeypatch.setattr(agents_router.llm, "candidates", lambda role: [("groq", "gpt-oss-120b")])
    r = client.get("/meta", headers=KEY).json()
    assert r["models"]["plan"] == ["groq:gpt-oss-120b"] and "key" not in str(r).lower()
