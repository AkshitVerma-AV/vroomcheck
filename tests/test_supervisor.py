"""Supervisor agent: ranking rules, freshness and the daily cap, triage notes handed to the Investigator,
and failures. Fakes stand in for Snowflake, the LLM and the Investigator."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck import config  # noqa: E402
from vroomcheck.agents import investigator, llm, runlog  # noqa: E402
from vroomcheck.agents import supervisor as sup  # noqa: E402

NOW = datetime(2026, 12, 4, 12, 0)


def alert(cid, priority, crash=0, fire=0, injured=0, deaths=0):
    return {"cluster_id": cid, "make": cid.split("__")[0], "model": cid.split("__")[1], "min_model_year": 2021,
            "max_model_year": 2025, "size": 40, "top_component": "ENGINE", "keywords": "stall, power",
            "n_crash": crash, "n_fire": fire, "n_injured": injured, "n_deaths": deaths, "priority": priority,
            "last_spike_month": "2026-09-01"}


ALERTS = pd.DataFrame([
    alert("JEEP__WRANGLER__013", 30.0),                          # highest priority, no harm
    alert("VOLKSWAGEN__ID-4__001", 18.9, crash=75, injured=45),  # tier 1
    alert("HONDA__PROLOGUE__005", 25.9, crash=3, injured=4),     # tier 2
    alert("FORD__F-250-SD__006", 17.7, fire=36),                 # tier 1 (fires)
    alert("ACURA__MDX__000", 20.2, crash=1),                     # tier 2
])


def test_safety_comes_before_priority():
    ranked = sup.rank_alerts(ALERTS, {}, NOW)
    assert [r["cluster_id"] for r in ranked] == [
        "VOLKSWAGEN__ID-4__001", "FORD__F-250-SD__006",          # tier 1, by priority
        "HONDA__PROLOGUE__005", "ACURA__MDX__000",               # tier 2
        "JEEP__WRANGLER__013"]                                   # tier 3, despite the top priority
    assert ranked[0]["tier"] == 1 and "75 crashes" in ranked[0]["harm"] and ranked[0]["rank"] == 1


def test_fresh_briefs_are_skipped_and_the_daily_cap_holds(monkeypatch):
    monkeypatch.setattr(config, "SUPERVISOR_DAILY_INVESTIGATIONS", 5)
    last = {"VOLKSWAGEN__ID-4__001": NOW - timedelta(days=2),     # fresh: skipped
            "FORD__F-250-SD__006": NOW - timedelta(days=30)}      # stale: investigated again
    ranked = sup.rank_alerts(ALERTS, last, NOW)
    picks, note = sup.choose(ranked, batch=3, done_today=0)
    assert [p["cluster_id"] for p in picks] == ["FORD__F-250-SD__006", "HONDA__PROLOGUE__005", "ACURA__MDX__000"]
    assert note is None
    picks, note = sup.choose(ranked, batch=3, done_today=4)
    assert len(picks) == 1 and "1 investigation" in note
    picks, note = sup.choose(ranked, batch=3, done_today=5)
    assert picks == [] and "daily cap" in note


@pytest.fixture
def world(monkeypatch):
    steps, asked = [], []
    monkeypatch.setattr(sup.q, "list_alerts", lambda *a, **k: ALERTS)
    monkeypatch.setattr(sup.q, "latest_brief_times", lambda: {})
    monkeypatch.setattr(sup.q, "investigations_today", lambda: 0)
    monkeypatch.setattr(sup.q, "cluster_complaints", lambda cid, k=2, harmful_extra=0: pd.DataFrame(
        {"narrative": [f"{cid}: the car braked hard with nothing ahead"] * k}))
    monkeypatch.setattr(runlog, "log_step", lambda run_id, agent, **kw: steps.append({"agent": agent, **kw}))
    monkeypatch.setattr(llm, "take_usage", lambda: (0, 0))
    monkeypatch.setattr(sup, "_GRAPH", None)

    def fake_investigate(cid, guidance=None, requested_by=None):
        asked.append({"cluster_id": cid, "guidance": guidance, "requested_by": requested_by})
        return {"run_id": f"investigate-{cid}", "title": f"brief for {cid}", "claims": [{}, {}], "rejected_claims": []}

    monkeypatch.setattr(investigator, "investigate", fake_investigate)
    return steps, asked


def test_supervisor_briefs_the_investigator_and_reports(world, monkeypatch):
    steps, asked = world
    monkeypatch.setattr(llm, "chat_json", lambda system, user, temperature=0.1, role="draft": {"notes": [
        {"cluster_id": "VOLKSWAGEN__ID-4__001", "why_now": "75 crashes", "focus": "check acceleration recalls"}]})
    rep = sup.supervise(batch=2)
    assert [a["cluster_id"] for a in asked] == ["VOLKSWAGEN__ID-4__001", "FORD__F-250-SD__006"]
    assert "check acceleration recalls" in asked[0]["guidance"]
    assert asked[1]["guidance"].startswith("Why now: Safety tier 1")       # no LLM note: the rules write one
    assert all(a["requested_by"] == rep["run_id"] for a in asked)
    assert [r["status"] for r in rep["results"]] == ["ok", "ok"] and rep["results"][0]["verified"] == 2
    assert [s["agent"] for s in steps] == ["supervisor", "triage", "dispatch", "dispatch", "report"]
    assert steps[0]["input"]["chosen"] == ["VOLKSWAGEN__ID-4__001", "FORD__F-250-SD__006"]


def test_dry_run_ranks_without_llm_or_investigations(world, monkeypatch):
    steps, asked = world
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: pytest.fail("a dry run must not call the LLM"))
    rep = sup.supervise(batch=3, dry_run=True)
    assert asked == [] and rep["dry_run"] and len(rep["picks"]) == 3
    assert [s["agent"] for s in steps] == ["supervisor", "triage", "report"]


def test_one_failed_investigation_does_not_stop_the_rest(world, monkeypatch):
    steps, asked = world
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: {"notes": []})

    def flaky(cid, guidance=None, requested_by=None):
        if cid == "VOLKSWAGEN__ID-4__001":
            raise RuntimeError("Groq unavailable")
        return {"run_id": "investigate-x", "title": "t", "claims": [], "rejected_claims": []}

    monkeypatch.setattr(investigator, "investigate", flaky)
    rep = sup.supervise(batch=2)
    assert [r["status"] for r in rep["results"]] == ["error", "ok"]
    assert any(s["agent"] == "dispatch" and s.get("status") == "error" for s in steps)


def test_investigator_passes_guidance_to_the_planner(monkeypatch):
    """The Supervisor's note reaches the Investigator's planner prompt and is recorded in the brief."""
    from tests.test_investigator import ALERT
    seen = []
    monkeypatch.setattr(investigator.q, "get_cluster", lambda cid: dict(ALERT))
    monkeypatch.setattr(investigator.q, "cluster_monthly", lambda cid: pd.DataFrame(
        {"month": pd.to_datetime(["2026-09-01"]), "n": [12]}))
    monkeypatch.setattr(investigator.q, "cluster_complaints", lambda cid, k=3, harmful_extra=0: pd.DataFrame())
    monkeypatch.setattr(investigator.q, "save_brief", lambda cid, b: None)
    monkeypatch.setattr(runlog, "log_step", lambda *a, **k: None)
    monkeypatch.setattr(llm, "take_usage", lambda: (0, 0))
    monkeypatch.setattr(config, "INVESTIGATOR_MIN_TOOL_CALLS", 0)
    monkeypatch.setattr(investigator, "_GRAPH", None)

    def fake(system, user, temperature=0.1, role="draft"):
        if role == "plan":
            seen.append(user)
            return {"action": "finish", "reason": "test"}
        return {"claims": []} if role == "draft" else {"results": []}

    monkeypatch.setattr(llm, "chat_json", fake)
    b = investigator.investigate("TOYOTA__TACOMA__001", guidance="Focus: check door-handle recalls.",
                                 requested_by="supervise-test")
    assert "Focus: check door-handle recalls." in seen[0] and "NOTE FROM WHOEVER ASKED" in seen[0]
    assert b["guidance"] == "Focus: check door-handle recalls." and b["requested_by"] == "supervise-test"


def test_triage_sees_typical_complaints_and_trusts_them(world, monkeypatch):
    seen = {}

    def fake(system, user, temperature=0.1, role="draft"):
        seen["system"], seen["rows"] = system, json.loads(user)
        return {"notes": []}

    monkeypatch.setattr(llm, "chat_json", fake)
    sup.supervise(batch=1)
    assert "trust the complaints" in seen["system"]
    row = seen["rows"][0]
    assert len(row["typical_complaints"]) == sup.TRIAGE_COMPLAINTS
    assert "braked hard" in row["typical_complaints"][0]


def test_triage_works_without_the_complaints(world, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("warehouse unreachable")

    monkeypatch.setattr(sup.q, "cluster_complaints", broken)
    assert sup._typical_complaints("X") == []


def test_no_daily_cap_by_default(monkeypatch):
    monkeypatch.setattr(config, "SUPERVISOR_DAILY_INVESTIGATIONS", 0)
    ranked = [{"rank": i, "cluster_id": f"A__B__{i:03d}", "fresh_brief": False} for i in range(1, 6)]
    picks, note = sup.choose(ranked, 3, done_today=50)
    assert [p["rank"] for p in picks] == [1, 2, 3] and note is None
