"""The dashboard's API client (app/api_client.py) against the real FastAPI app, with fakes for Snowflake and
the agents: it must hand the pages the same types the backend functions did (DataFrames with Timestamps,
None for a missing brief, ReviewError and GuardrailError), and wait for background jobs."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import api_client

from api import security
from api.main import app
from api.routers import agents as agents_router
from api.routers import data as data_router
from api.settings import settings
from vroomcheck.agents.ask import GuardrailError
from vroomcheck.agents.review import ReviewError


@pytest.fixture
def vc(monkeypatch, no_real_agents):
    monkeypatch.setattr(settings, "api_keys", ["test-key"])
    monkeypatch.setattr(api_client, "POLL_SECONDS", 0.01)
    security.ask_limit.reset()
    security.runs_limit.reset()
    monkeypatch.setattr(data_router.q, "get_cluster", lambda cid: {"cluster_id": cid})
    return api_client.connect("http://testserver", "test-key", http=TestClient(app))


def test_without_an_api_url_the_dashboard_calls_the_backend_directly():
    from vroomcheck.services import queries
    assert api_client.MODE == "direct" and api_client.q is queries


def test_wrong_key_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(settings, "api_keys", ["test-key"])
    bad = api_client.connect("http://testserver", "wrong", http=TestClient(app))
    with pytest.raises(api_client.ApiError) as e:
        bad["ui"].overview()
    assert e.value.status == 401


def test_tables_come_back_as_dataframes_with_timestamps(vc, monkeypatch):
    monkeypatch.setattr(agents_router.q, "review_queue", lambda limit: pd.DataFrame({
        "run_id": ["investigate-1"], "saved_at": [pd.Timestamp("2026-12-05 16:31:43")], "reviewed_at": [pd.NaT],
        "review_status": ["waiting"], "verified": [4]}))
    df = vc["q"].review_queue()
    assert isinstance(df, pd.DataFrame) and df.saved_at.iloc[0] == pd.Timestamp("2026-12-05 16:31:43")
    assert pd.isna(df.reviewed_at.iloc[0]) and df.verified.iloc[0] == 4


def test_an_empty_table_keeps_its_columns(vc, monkeypatch):
    monkeypatch.setattr(agents_router.q, "list_runs", lambda cid, limit: pd.DataFrame())
    df = vc["q"].list_runs("A__B__001")
    assert df.empty and {"run_id", "started_at", "seconds"} <= set(df.columns)


def test_alert_filters_map_onto_the_api(vc, monkeypatch):
    seen = []
    monkeypatch.setattr(data_router.q, "list_alerts", lambda s, m, n: seen.append((s, m, n)) or pd.DataFrame(
        {"cluster_id": ["X__Y__001"], "last_spike_month": [pd.Timestamp("2026-10-01")]}))
    df = vc["q"].list_alerts("EMERGING", None, 500)
    vc["q"].list_alerts(None)
    assert seen == [("EMERGING", None, 500), (None, None, 50)]
    assert df.last_spike_month.iloc[0] == pd.Timestamp("2026-10-01")


def test_vin_check_keeps_nhtsa_errors_and_rebuilds_tables(vc, monkeypatch):
    monkeypatch.setattr(data_router.q, "vin_check", lambda vin: {"vehicle": {"error_text": "bad check digit"},
                                                                 "error": "NHTSA could not decode this VIN"})
    bad = vc["q"].vin_check("11111111111111111")
    assert bad["error"].startswith("NHTSA") and bad["vehicle"]["error_text"] == "bad check digit"
    monkeypatch.setattr(data_router.q, "vin_check", lambda vin: {
        "vehicle": {"make": "TESLA"}, "live_recall_count": 0, "recalls": pd.DataFrame(),
        "unrecalled_patterns": pd.DataFrame({"cluster_id": ["T__3__001"], "status": ["EMERGING"]}),
        "complaints_by_component": pd.DataFrame()})
    ok = vc["q"].vin_check("5YJ3E1EA7KF000000")
    assert len(ok["unrecalled_patterns"][ok["unrecalled_patterns"].status == "EMERGING"]) == 1
    assert ok["recalls"].empty and "campno" in ok["recalls"].columns


def test_a_missing_brief_is_none_and_a_found_one_matches_the_old_shape(vc, monkeypatch):
    monkeypatch.setattr(agents_router.q, "load_brief", lambda cid: None)
    assert vc["q"].load_brief("A__B__001") is None
    monkeypatch.setattr(agents_router.q, "load_brief", lambda cid: {"run_id": "r1", "title": "t", "evidence": {"C-1": {}}})
    monkeypatch.setattr(agents_router.q, "latest_review", lambda run_id: None)
    b = vc["q"].load_brief("A__B__001")
    assert b == {"run_id": "r1", "title": "t", "evidence": {"C-1": {}}}


def test_llm_settings_come_from_meta(vc, monkeypatch):
    monkeypatch.setattr(agents_router.llm, "active_provider", lambda: "groq")
    monkeypatch.setattr(agents_router.llm, "candidates", lambda role: [("groq", "openai/gpt-oss-120b")])
    assert vc["llm"].active_provider() == "groq"
    assert vc["llm"].candidates("draft") == [("groq", "openai/gpt-oss-120b")]


def test_investigate_waits_for_the_job(vc, monkeypatch):
    monkeypatch.setattr(agents_router.investigator, "investigate", lambda cid: {"run_id": "investigate-7", "cluster_id": cid})
    assert vc["investigate"]("KIA__SOUL__002")["run_id"] == "investigate-7"
    monkeypatch.setattr(agents_router.graph, "generate_brief", lambda cid: {"run_id": "brief-3"})
    assert vc["generate_brief"]("KIA__SOUL__003")["run_id"] == "brief-3"


def test_run_during_a_send_back_shows_the_send_backs_new_brief(vc, monkeypatch):
    import threading

    release = threading.Event()
    monkeypatch.setattr(agents_router.review, "decide", lambda *a: release.wait(5) and {
        "review_id": "review-1", "run_id": "investigate-old", "decision": "sent_back",
        "follow_up_run_id": "investigate-new", "follow_up_title": "Better brief"})
    resp = TestClient(app).post("/reviews", headers={"X-API-Key": "test-key"}, json={
        "run_id": "investigate-old", "cluster_id": "A__B__009", "decision": "send_back", "reviewer": "Ethan",
        "comment": "Cite the fire complaints."})
    assert resp.status_code == 202
    threading.Timer(0.2, release.set).start()
    out = vc["investigate"]("A__B__009")                 # joins the send-back instead of a second run
    assert out["run_id"] == "investigate-new" and out["title"] == "Better brief"


def test_a_failed_job_raises(vc, monkeypatch):
    def boom(cid):
        raise RuntimeError("all LLM providers unavailable")

    monkeypatch.setattr(agents_router.investigator, "investigate", boom)
    with pytest.raises(api_client.ApiError, match="all LLM providers unavailable"):
        vc["investigate"]("KIA__SOUL__004")


def test_supervise_waits_for_the_report(vc, monkeypatch):
    monkeypatch.setattr(agents_router.supervisor, "supervise", lambda batch: {
        "run_id": "supervise-1", "picks": [], "results": [{"cluster_id": "A__B__001", "status": "ok", "title": "t",
                                                           "verified": 3}], "cap_note": None, "notes": []})
    rep = vc["sup"].supervise(1)
    assert rep["results"][0]["status"] == "ok" and rep["results"][0]["verified"] == 3


def test_supervisor_inputs(vc, monkeypatch):
    monkeypatch.setattr(agents_router.q, "investigations_today", lambda: 2)
    monkeypatch.setattr(agents_router.q, "latest_brief_times",
                        lambda: {"A__B__001": pd.Timestamp("2026-12-05 08:24:51.87")})
    assert vc["q"].investigations_today() == 2
    assert vc["q"].latest_brief_times() == {"A__B__001": pd.Timestamp("2026-12-05 08:24:51.87")}


def test_review_errors_become_review_errors(vc, monkeypatch):
    with pytest.raises(ReviewError, match="reason"):
        vc["decide"]("investigate-1", "A__B__001", "reject", "Ethan", "no")
    monkeypatch.setattr(agents_router.review, "decide", lambda *a: {
        "review_id": "review-1", "decision": "sent_back", "follow_up_run_id": "investigate-2", "follow_up_title": "t"})
    rec = vc["decide"]("investigate-1", "A__B__001", "send_back", "Ethan", "Cite the fire complaints.")
    assert rec["follow_up_run_id"] == "investigate-2"


def test_rerun_guardrail_refusal_is_a_guardrail_error(vc, monkeypatch):
    def refuse(sql):
        raise GuardrailError("only SELECT is allowed")

    monkeypatch.setattr(agents_router.asker, "rerun_sql", refuse)
    with pytest.raises(GuardrailError):
        vc["asker"].rerun_sql("delete from x")
    monkeypatch.setattr(agents_router.asker, "rerun_sql", lambda sql: (["n"], [[3]]))
    assert vc["asker"].rerun_sql("select 3 as n") == (["n"], [[3]])


# ------------------------------------------------------------------ what a person sees when a run is refused
@pytest.mark.parametrize("status, detail, what, level, words", [
    (429, "Limit reached: 6 agent run calls per hour. Try again in 12 min.", "investigation", "warning",
     ["hourly limit for investigations", "Try again in 12 min."]),
    (429, "Limit reached: 30 Ask Vroomcheck calls per hour. Try again in 3 min.", "question", "warning",
     ["hourly limit for questions", "Try again in 3 min."]),
    (504, "still running", "investigation", "warning", ["still running", "appear in Review"]),
    (500, "The investigator failed: LLMUnavailable: no model could answer", "investigation", "error",
     ["AI service has reached its usage limit"]),
    (500, "Internal error (id 3f9a2c1b)", "supervisor", "error", ["Supervisor run could not finish", "3f9a2c1b"]),
    (0, "Could not reach the Vroomcheck API", "investigation", "warning", ["not answering", "waking up"]),
])
def test_refusals_and_failures_are_explained_plainly(status, detail, what, level, words):
    got_level, text = api_client.explain(api_client.ApiError(status, detail), what)
    assert got_level == level and all(w in text for w in words)
    assert "ApiError" not in text and "Traceback" not in text


def test_a_refused_run_gives_a_plain_reason(vc, monkeypatch):
    monkeypatch.setattr(settings, "runs_per_hour", 1)            # a limit someone switched on
    monkeypatch.setattr(agents_router.investigator, "investigate", lambda cid: {"run_id": "r1"})
    vc["investigate"]("KIA__SOUL__008")
    with pytest.raises(api_client.ApiError) as e:
        vc["investigate"]("KIA__SOUL__009")
    level, text = api_client.explain(e.value, "investigation")
    assert level == "warning" and text.startswith("The hourly limit for investigations") and "Try again in" in text


def test_a_refused_send_back_is_a_review_error_with_a_plain_reason(vc, monkeypatch):
    monkeypatch.setattr(settings, "runs_per_hour", 1)            # a limit someone switched on, already used
    monkeypatch.setattr(agents_router.investigator, "investigate", lambda cid: {"run_id": "r1"})
    vc["investigate"]("KIA__SOUL__008")
    with pytest.raises(ReviewError, match="hourly limit for investigations"):
        vc["decide"]("investigate-1", "A__B__001", "send_back", "Ethan", "Cite the fire complaints.")


def test_a_failed_send_back_says_the_decision_was_saved(vc, monkeypatch):
    def boom(*a):
        raise RuntimeError("no model could answer for role 'plan'")

    monkeypatch.setattr(agents_router.review, "decide", boom)
    with pytest.raises(ReviewError, match="Your send-back was saved"):
        vc["decide"]("investigate-1", "A__B__001", "send_back", "Ethan", "Cite the fire complaints.")


# ------------------------------------------------------------------ no limits by default; the AI provider's limit is shown
def test_by_default_there_is_no_hourly_limit(vc, monkeypatch):
    from api.settings import Settings
    monkeypatch.delenv("VC_API_RUNS_PER_HOUR", raising=False)
    monkeypatch.delenv("VC_API_ASK_PER_HOUR", raising=False)
    fresh = Settings()
    assert fresh.runs_per_hour == 0 and fresh.ask_per_hour == 0
    monkeypatch.setattr(settings, "runs_per_hour", 0)
    monkeypatch.setattr(agents_router.investigator, "investigate", lambda cid: {"run_id": f"r-{cid}"})
    assert [vc["investigate"](f"A__B__{i:03d}")["run_id"] for i in range(10)][-1] == "r-A__B__009"


def test_a_brief_finished_from_a_template_is_flagged():
    from vroomcheck.agents.llm import hit_ai_limit
    assert hit_ai_limit({"generated_by": "template (LLM unavailable)"})
    assert hit_ai_limit({"stop_reason": "LLM unavailable", "generated_by": "gpt-6.2-sol"})
    assert not hit_ai_limit({"generated_by": "gpt-6.2-sol", "stop_reason": "planner judged the evidence sufficient"})
    assert not hit_ai_limit(None)
