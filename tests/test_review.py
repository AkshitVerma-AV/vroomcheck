"""Human approval step: what each decision records, the rules for reviewers and comments, and that
"send back" re-runs the Investigator with the comment. Fakes stand in for Snowflake and the agents."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.agents import investigator, runlog  # noqa: E402
from vroomcheck.agents import review  # noqa: E402


@pytest.fixture
def world(monkeypatch):
    saved, follow_ups, steps, asked = [], [], [], []
    monkeypatch.setattr(review.q, "save_review", lambda r: saved.append(dict(r)))
    monkeypatch.setattr(review.q, "set_review_follow_up", lambda rid, run: follow_ups.append((rid, run)))
    monkeypatch.setattr(runlog, "log_step", lambda run_id, agent, **kw: steps.append({"agent": agent, **kw}))

    def fake_investigate(cid, guidance=None, requested_by=None):
        asked.append({"cluster_id": cid, "guidance": guidance, "requested_by": requested_by})
        return {"run_id": "investigate-new", "title": "Revised brief"}

    monkeypatch.setattr(investigator, "investigate", fake_investigate)
    return saved, follow_ups, steps, asked


def test_approve_records_the_decision_and_publishes(world):
    saved, follow_ups, steps, asked = world
    rec = review.decide("investigate-1", "VOLKSWAGEN__ID-4__001", "approve", "  Ethan   Gomes ")
    assert saved[0]["decision"] == "approved" and saved[0]["reviewer"] == "Ethan Gomes"
    assert saved[0]["comment"] is None and rec["follow_up_run_id"] is None
    assert asked == [] and follow_ups == []
    assert steps[0]["agent"] == "human_review" and steps[0]["input"]["decision"] == "approved"
    assert "cluster_id" not in steps[0]["input"]        # a review must not show up as one of the alert's runs
    assert review.status_label("approved") == "approved and published"


@pytest.mark.parametrize("decision", ["reject", "send_back"])
def test_reject_and_send_back_need_a_reason(world, decision):
    saved = world[0]
    with pytest.raises(review.ReviewError, match="reason is required"):
        review.decide("investigate-1", "X__Y__001", decision, "Ethan", "  ")
    assert saved == []


def test_a_reviewer_name_is_required_and_decisions_are_checked(world):
    with pytest.raises(review.ReviewError, match="your name"):
        review.decide("investigate-1", "X__Y__001", "approve", "")
    with pytest.raises(review.ReviewError, match="unknown decision"):
        review.decide("investigate-1", "X__Y__001", "publish", "Ethan")
    assert world[0] == []


def test_reject_keeps_the_reason(world):
    saved, _, _, asked = world
    review.decide("investigate-1", "FORD__F-250-SD__006", "reject", "Ethan", "Cites an unrelated hinge bulletin.")
    assert saved[0]["decision"] == "rejected" and saved[0]["comment"] == "Cites an unrelated hinge bulletin."
    assert asked == []


def test_send_back_reinvestigates_with_the_comment_and_links_the_new_run(world):
    saved, follow_ups, steps, asked = world
    rec = review.decide("investigate-1", "CHEVROLET__BLAZER__001", "send_back", "Ethan",
                        "MY2020 and MY2023 are not elevated after correction; check NHTSA investigations.")
    assert asked[0]["cluster_id"] == "CHEVROLET__BLAZER__001"
    assert "not elevated after correction" in asked[0]["guidance"] and "Ethan" in asked[0]["guidance"]
    assert asked[0]["requested_by"] == rec["review_id"] == saved[0]["review_id"]
    assert follow_ups == [(rec["review_id"], "investigate-new")] and rec["follow_up_title"] == "Revised brief"
    assert steps[0]["input"]["follow_up_run"] == "investigate-new"


def test_the_writer_sees_a_reviewers_comment(monkeypatch):
    """On a sent-back brief the reviewer's comment reaches the writer as well as the planner."""
    import pandas as pd

    from tests.test_investigator import ALERT
    from vroomcheck import config
    from vroomcheck.agents import llm

    writer_saw = []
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
            return {"action": "finish", "reason": "test"}
        if role == "draft":
            writer_saw.append(user)
            return {"claims": []}
        return {"results": []}

    monkeypatch.setattr(llm, "chat_json", fake)
    investigator.investigate("TOYOTA__TACOMA__001", guidance="Drop the unrelated recall claim.",
                             requested_by="review-20261204T120000-abc123")
    assert "A REVIEWER SENT THE PREVIOUS BRIEF BACK" in writer_saw[0]
    assert "Drop the unrelated recall claim." in writer_saw[0]
