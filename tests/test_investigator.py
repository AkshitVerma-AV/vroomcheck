"""Defect Investigator: the plan / act / reflect loop, its limits and its logging. A scripted fake LLM
and fake tools stand in for Groq and Snowflake, so no keys or warehouse are needed."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck import config  # noqa: E402
from vroomcheck.agents import investigator as inv  # noqa: E402
from vroomcheck.agents import llm, runlog, tools  # noqa: E402

ALERT = {"cluster_id": "TOYOTA__TACOMA__001", "make": "TOYOTA", "model": "TACOMA", "min_model_year": 2015,
         "max_model_year": 2026, "size": 64, "top_component": "STRUCTURE", "keywords": "door, handle",
         "n_crash": 0, "n_fire": 0, "n_injured": 1, "n_deaths": 0, "status": "EMERGING",
         "first_spike_month": "2026-05-01", "last_spike_month": "2026-09-01", "matched_campno": None}

FAKE_RESULTS = {
    "search_complaints": {"complaints": [
        {"id": "C-1", "vehicle": "2025 TOYOTA TACOMA", "crash": False, "fire": False, "injured": 0,
         "text": "interior door handle broke and the door would not open from inside"}]},
    "affected_model_years": {"cluster_id": "TOYOTA__TACOMA__001", "elevated_years": [2025], "years": []},
    "similar_recalls": {"recalls": [{"id": "R-20V151000", "similarity": 0.71, "makes": "LAMBORGHINI",
                                     "defect": "interior door handle may fail", "consequence": "occupants trapped"}]},
    "harm_counts": {"scope": "TOYOTA__TACOMA__001", "complaints": 64, "crashes": 0, "fires": 0,
                    "injured": 1, "deaths": 0, "example_ids": ["C-1"]},
}


@pytest.fixture
def world(monkeypatch):
    """Fake warehouse, tools and run log; returns the list of logged steps."""
    steps = []
    monkeypatch.setattr(inv.q, "get_cluster", lambda cid: dict(ALERT))
    monkeypatch.setattr(inv.q, "cluster_monthly",
                        lambda cid: pd.DataFrame({"month": pd.to_datetime(["2026-08-01", "2026-09-01"]), "n": [9, 12]}))
    monkeypatch.setattr(inv.q, "cluster_complaints", lambda cid, k=3, harmful_extra=0: pd.DataFrame([{
        "odino": 9, "received_date": "2026-09-01", "model_year": 2025, "primary_component": "STRUCTURE",
        "is_crash": False, "is_fire": False, "injured": 0, "deaths": 0,
        "narrative": "THE INTERIOR DOOR HANDLE SNAPPED AND I COULD NOT GET OUT"}]))
    monkeypatch.setattr(inv.q, "save_brief", lambda cid, brief: None)
    monkeypatch.setattr(tools, "call_tool", lambda name, args: FAKE_RESULTS.get(name, {"error": "tool failed"}))
    monkeypatch.setattr(runlog, "log_step", lambda run_id, agent, **kw: steps.append({"agent": agent, **kw}))
    monkeypatch.setattr(llm, "active_provider", lambda: "groq")
    monkeypatch.setattr(llm, "take_usage", lambda: (100, 20))
    monkeypatch.setattr(inv, "_GRAPH", None)
    monkeypatch.setattr(config, "INVESTIGATOR_MIN_TOOL_CALLS", 0)   # tests of the guardrail switch it on
    return steps


def script_llm(monkeypatch, plans, verdict="supported"):
    """Planner answers come from `plans` in order; the writer and verifier give fixed answers."""
    plans = list(plans)

    def fake(system, user, temperature=0.1, role="draft"):
        if role == "plan":
            return plans.pop(0) if plans else {"action": "finish", "reason": "enough"}
        if role == "verify":
            import json
            idx = [c["index"] for c in json.loads(user)["claims"]]
            return {"results": [{"index": i, "verdict": verdict, "reason": "checked"} for i in idx]}
        return {"title": "Tacoma door handles", "risk_level": "HIGH", "summary": "Handles break.",
                "component": "interior door handle", "affected_model_years": [2025],
                "severity": {"crashes": 0, "fires": 0, "injured": 1, "deaths": 0},
                "claims": [{"text": "Interior door handles break.", "citations": ["C-1"]},
                           {"text": "A similar handle defect was recalled.", "citations": ["R-20V151000"]}],
                "recommended_action": "Open a preliminary evaluation."}

    monkeypatch.setattr(llm, "chat_json", fake)


def call(tool, **args):
    return {"action": "call_tool", "tool": tool, "args": args, "reason": f"need {tool}"}


def test_investigator_chooses_tools_then_stops_by_itself(world, monkeypatch):
    script_llm(monkeypatch, [call("search_complaints", query="door handle", make="TOYOTA", model="TACOMA"),
                             call("affected_model_years", cluster_id="TOYOTA__TACOMA__001"),
                             call("similar_recalls", cluster_id="TOYOTA__TACOMA__001"),
                             call("harm_counts", cluster_id="TOYOTA__TACOMA__001"),
                             {"action": "finish", "reason": "enough evidence"}])
    brief = inv.investigate("TOYOTA__TACOMA__001")
    assert brief["tool_calls"] == 4 and brief["stop_reason"] == "planner judged the evidence sufficient"
    assert [s["tool"] for s in brief["investigation"]] == ["search_complaints", "affected_model_years",
                                                           "similar_recalls", "harm_counts"]
    assert {"C-1", "R-20V151000"} <= set(brief["evidence"]) and len(brief["claims"]) == 2
    assert brief["findings"]["affected_model_years"]["elevated_years"] == [2025]
    agents = [s["agent"] for s in world]
    assert agents[0] == "investigator" and world[0]["input"] == {"cluster_id": "TOYOTA__TACOMA__001"}
    assert agents.count("plan") == 1 and agents.count("reflect") == 4
    assert agents[-3:] == ["writer", "verifier_agent", "publish"]


def test_tool_call_limit_stops_a_planner_that_never_finishes(world, monkeypatch):
    monkeypatch.setattr(config, "INVESTIGATOR_MAX_TOOL_CALLS", 3)
    monkeypatch.setattr(config, "INVESTIGATOR_MAX_DRAFTS", 1)       # this test is about the first phase only
    script_llm(monkeypatch, [call("search_complaints", query=f"door {i}") for i in range(10)])
    brief = inv.investigate("TOYOTA__TACOMA__001")
    assert brief["tool_calls"] == 3 and "tool calls" in brief["stop_reason"]
    assert any(s["agent"] == "reflect" and s.get("status") == "stopped" for s in world)


def test_repeated_failures_stop_the_investigation(world, monkeypatch):
    monkeypatch.setattr(config, "INVESTIGATOR_MAX_DRAFTS", 1)
    script_llm(monkeypatch, [call("related_tsbs", make="TOYOTA", model="TACOMA", year_from=2015, year_to=2026,
                                  k=i) for i in range(10)])   # the fake returns an error for related_tsbs
    brief = inv.investigate("TOYOTA__TACOMA__001")
    assert brief["tool_calls"] == inv.MAX_FAILURES and "failed in a row" in brief["stop_reason"]


def test_repeat_calls_are_skipped_not_rerun(world, monkeypatch):
    runs = []
    monkeypatch.setattr(tools, "call_tool", lambda name, args: runs.append(name) or FAKE_RESULTS[name])
    same = call("harm_counts", cluster_id="TOYOTA__TACOMA__001")
    script_llm(monkeypatch, [same, dict(same), {"action": "finish", "reason": "done"}])
    brief = inv.investigate("TOYOTA__TACOMA__001")
    assert runs == ["harm_counts"] and brief["tool_calls"] == 2
    assert any(s.get("status") == "duplicate" for s in world)


def test_unsupported_claims_are_not_published(world, monkeypatch):
    script_llm(monkeypatch, [call("search_complaints", query="door handle")], verdict="unsupported")
    brief = inv.investigate("TOYOTA__TACOMA__001")
    assert brief["claims"] == [] and len(brief["rejected_claims"]) == 2
    assert brief["attempts"] == config.INVESTIGATOR_MAX_DRAFTS and brief["revisions"] == config.INVESTIGATOR_MAX_DRAFTS - 1


def test_typical_complaints_are_read_first_and_open_questions_shrink(world, monkeypatch):
    seen = []

    def planner_sees(system, user, temperature=0.1, role="draft"):
        if role == "plan":
            seen.append(user)
            return call("affected_model_years", cluster_id="TOYOTA__TACOMA__001") if len(seen) == 1 else \
                {"action": "finish", "reason": "done"}
        return {"claims": []}

    monkeypatch.setattr(llm, "chat_json", planner_sees)
    brief = inv.investigate("TOYOTA__TACOMA__001")
    assert "C-9" in brief["evidence"] and "DOOR HANDLE SNAPPED" in seen[0]
    assert "which model years are affected" in seen[0] and "which model years are affected" not in seen[1]


def test_plan_role_thinks_harder_than_the_others():
    assert llm._effort("plan") == config.REASONING_EFFORT_PLAN
    assert llm._effort("verify") == config.REASONING_EFFORT
    assert llm._groq_kwargs("openai/gpt-oss-120b", "medium") == {"reasoning_effort": "medium"}


def test_rejected_claim_goes_back_to_the_planner_which_finds_evidence(world, monkeypatch):
    """The verifier rejects the recall claim; the planner gets it with the reason, fetches recalls, and
    the redraft (which keeps the verified claim) passes."""
    plans, writer_saw, checks, fetched = [], [], [], []

    def fake(system, user, temperature=0.1, role="draft"):
        if role == "plan":
            plans.append(user)
            if len(plans) == 1:
                return call("search_complaints", query="door handle")
            if "REJECTED THESE CLAIMS" in user and not fetched:
                fetched.append(True)
                return call("similar_recalls", cluster_id="TOYOTA__TACOMA__001")
            return {"action": "finish", "reason": "done"}
        if role == "verify":
            import json
            items = json.loads(user)["claims"]
            checks.append(items)
            first = len(checks) == 1
            return {"results": [{"index": c["index"], "verdict": "unsupported" if first and "recall" in c["claim"]
                                 else "supported", "reason": "the cited recall is about a different part"}
                                for c in items]}
        writer_saw.append(user)
        return {"title": "t", "risk_level": "HIGH", "summary": "Handles break.",
                "claims": [{"text": "Interior door handles break.", "citations": ["C-1"]},
                           {"text": "A similar handle recall exists.", "citations": ["C-1"]}]}

    monkeypatch.setattr(llm, "chat_json", fake)
    brief = inv.investigate("TOYOTA__TACOMA__001")
    replan = [p for p in plans if "REJECTED THESE CLAIMS" in p]
    assert replan and "A similar handle recall exists." in replan[0] and "different part" in replan[0]
    assert "QUESTIONS STILL OPEN" not in replan[0]                     # a revision focuses on the rejected claims
    assert "R-20V151000" in brief["evidence"]                           # found while revising
    assert "KEEP THESE VERIFIED CLAIMS" in writer_saw[1] and "Interior door handles break." in writer_saw[1]
    assert brief["revisions"] == 1 and brief["attempts"] == 2 and len(brief["claims"]) == 2
    agents = [s["agent"] for s in world]
    assert "revise" in agents and "replan" in agents
    assert agents.index("revise") < agents.index("replan") < len(agents) - agents[::-1].index("writer")


def test_a_revision_has_its_own_small_tool_allowance(world, monkeypatch):
    monkeypatch.setattr(config, "INVESTIGATOR_MAX_DRAFTS", 2)
    monkeypatch.setattr(config, "INVESTIGATOR_REVISION_TOOL_CALLS", 2)
    script_llm(monkeypatch, [call("search_complaints", query="door"), {"action": "finish", "reason": "ok"}]
               + [call("search_complaints", query=f"door {i}") for i in range(10)], verdict="unsupported")
    brief = inv.investigate("TOYOTA__TACOMA__001")
    assert brief["tool_calls"] == 1 + 2 and "revision" in brief["stop_reason"]
    assert any(s["agent"] == "replan" and s.get("status") == "stopped" for s in world)


def test_statistics_and_findings_are_citable_evidence(world, monkeypatch):
    """Numbers in a brief must trace to a record too: the alert's statistics are A-ALERT and each numeric
    tool result an F- record, so the verifier can check a claim like '49 complaints vs 5.3 expected'."""
    writer_saw = []
    script_llm(monkeypatch, [call("affected_model_years", cluster_id="TOYOTA__TACOMA__001"),
                             call("harm_counts", cluster_id="TOYOTA__TACOMA__001")])
    real = llm.chat_json

    def spy(system, user, temperature=0.1, role="draft"):
        if role == "draft":
            writer_saw.append(user)
        return real(system, user, temperature, role)

    monkeypatch.setattr(llm, "chat_json", spy)
    brief = inv.investigate("TOYOTA__TACOMA__001")
    ev = brief["evidence"]
    assert "64 complaints" in ev["A-ALERT"]["text"] and "2026-09: 12" in ev["A-ALERT"]["text"]
    assert "elevated years [2025]" in ev["F-MODEL-YEARS"]["text"]
    assert "1 injured" in ev["F-HARM"]["text"] and ev["F-HARM"]["type"] == "finding"
    assert '"A-ALERT"' in writer_saw[0] and '"F-HARM"' in writer_saw[0]


def test_guardrail_keeps_a_planner_from_stopping_before_the_basic_checks(world, monkeypatch):
    """In testing the planner claimed 'all questions addressed' without calling a tool. Below the minimum,
    the guardrail runs the next untried check itself; the planner's own choices resume afterwards."""
    monkeypatch.setattr(config, "INVESTIGATOR_MIN_TOOL_CALLS", 3)
    script_llm(monkeypatch, [{"action": "finish", "reason": "all open questions addressed"}] * 4)
    brief = inv.investigate("TOYOTA__TACOMA__001")
    tools_run = [s["tool"] for s in brief["investigation"]]
    assert tools_run[:3] == ["affected_model_years", "harm_counts", "vehicle_recalls"]   # guardrail, in order
    guarded = [s for s in world if s.get("status") == "guardrail"]
    assert len(guarded) == 3 and "all open questions addressed" in guarded[0]["output_summary"]
    assert tools_run[3:] == []          # minimum reached: the planner's next finish is accepted


def test_bulletins_and_investigations_are_separate_checks(world, monkeypatch):
    """Both are checked: with one shared question the planner always picked bulletins and never saw
    NHTSA investigations (it missed RQ24012 'Loss of Motive Power' on the Jeep Wrangler 4xe)."""
    monkeypatch.setattr(config, "INVESTIGATOR_MIN_TOOL_CALLS", 6)
    script_llm(monkeypatch, [{"action": "finish", "reason": "enough"}] * 7)
    brief = inv.investigate("TOYOTA__TACOMA__001")
    assert [s["tool"] for s in brief["investigation"]] == [
        "affected_model_years", "harm_counts", "vehicle_recalls", "similar_recalls", "related_tsbs",
        "related_investigations"]


@pytest.mark.parametrize("text,unsafe", [
    ("Advise owners to disable the forward collision avoidance system until an update.", True),
    ("Tell drivers to turn off the lane-keeping assist.", True),
    ("Open a preliminary evaluation and request warranty data from Honda.", False),
    ("Monitor for crashes; several vehicles were left disabled on the highway.", False),
    ("", True),
])
def test_unsafe_recommendations_are_never_published(text, unsafe):
    from vroomcheck.agents.graph import SAFE_ACTION, safe_action
    action, why = safe_action(text)
    assert (action == SAFE_ACTION and why is not None) if unsafe else (action == text and why is None)


def test_investigator_brief_replaces_an_unsafe_action(world, monkeypatch):
    script_llm(monkeypatch, [call("harm_counts", cluster_id="TOYOTA__TACOMA__001")])
    real = llm.chat_json

    def unsafe_writer(system, user, temperature=0.1, role="draft"):
        out = real(system, user, temperature, role)
        if role == "draft":
            out["recommended_action"] = "Advise owners to disable automatic emergency braking."
        return out

    monkeypatch.setattr(llm, "chat_json", unsafe_writer)
    brief = inv.investigate("TOYOTA__TACOMA__001")
    assert "disable" not in brief["recommended_action"] and "preliminary evaluation" in brief["recommended_action"]
    assert "disable" in brief["recommended_action_replaced"]


def test_no_matching_vehicle_recall_becomes_a_citable_finding(world, monkeypatch):
    """When no recall on the vehicle matches, "no recall covers it yet" is evidence the writer can cite."""
    from vroomcheck.agents import tools
    note = "none of the 24 recalls for 2015-2026 TOYOTA TACOMA closely matches this failure: no recall covers it yet"
    monkeypatch.setattr(tools, "call_tool", lambda name, args: {"recalls": [], "note": note}
                        if name == "vehicle_recalls" else FAKE_RESULTS.get(name, {"error": "tool failed"}))
    script_llm(monkeypatch, [call("vehicle_recalls", make="TOYOTA", model="TACOMA", year_from=2015, year_to=2026,
                                  query="door handle breaks")])
    brief = inv.investigate("TOYOTA__TACOMA__001")
    assert "no recall covers it yet" in brief["evidence"]["F-VEHICLE-RECALLS"]["text"]
    assert brief["findings"]["vehicle_recalls"]["note"] == note


def test_verifier_sees_a_recalls_model_years():
    from vroomcheck.agents.graph import _verifier_record

    rec = _verifier_record({"type": "recall", "text": "connecting rod bearings may wear. Consequence: engine stall",
                            "date": "2021-09-17", "model_years": [2017], "vehicles_affected": 137000,
                            "similarity": 0.27, "makes": "HYUNDAI", "models": "TUCSON"})
    assert rec["model_years"] == [2017] and rec["vehicles_affected"] == 137000 and rec["models"] == "TUCSON"
    assert "similarity" not in rec                     # scoring fields stay out
