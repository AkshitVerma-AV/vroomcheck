"""Evaluation scoring: run costs, model-year scores, planted mistakes and recalled-alert scoring.
No warehouse or LLM is needed."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.evaluation import agent_eval as ev  # noqa: E402


def test_run_cost_prices_paid_models_only():
    steps = pd.DataFrame([
        {"tool": "gpt-6.2-sol", "tokens_in": 1_000_000, "tokens_out": 100_000},     # $2 + $1
        {"tool": "openai/gpt-oss-20b", "tokens_in": 500_000, "tokens_out": 50_000},  # free
        {"tool": "warehouse", "tokens_in": 0, "tokens_out": 0},
    ])
    assert ev.run_cost(steps) == pytest.approx(3.0)


def test_summarize_runs_counts_tools_guardrails_and_models():
    steps = pd.DataFrame([
        {"run_id": "investigate-a", "agent": "plan", "tool": "gpt-6.2-sol", "status": "ok", "tokens_in": 1000,
         "tokens_out": 100, "seconds": 2.0, "created_at": pd.Timestamp("2026-12-04 07:00")},
        {"run_id": "investigate-a", "agent": "reflect", "tool": "gpt-6.2-sol", "status": "guardrail", "tokens_in": 1000,
         "tokens_out": 100, "seconds": 2.0, "created_at": pd.Timestamp("2026-12-04 07:01")},
        {"run_id": "investigate-a", "agent": "tool", "tool": "harm_counts", "status": "ok", "tokens_in": 0,
         "tokens_out": 0, "seconds": 0.5, "created_at": pd.Timestamp("2026-12-04 07:01")},
        {"run_id": "investigate-b", "agent": "tool", "tool": "similar_recalls", "status": "ok", "tokens_in": 0,
         "tokens_out": 0, "seconds": 1.0, "created_at": pd.Timestamp("2026-12-01 07:00")},
        {"run_id": "investigate-b", "agent": "revise", "tool": "rules", "status": "ok", "tokens_in": 0,
         "tokens_out": 0, "seconds": 0.0, "created_at": pd.Timestamp("2026-12-01 07:01")},
    ])
    runs = ev.summarize_runs(steps).set_index("run_id")
    assert runs.loc["investigate-a", "tool_calls"] == 1 and runs.loc["investigate-a", "guardrail_steps"] == 1
    assert bool(runs.loc["investigate-a", "openai"]) and not bool(runs.loc["investigate-b", "openai"])
    assert runs.loc["investigate-b", "revisions"] == 1 and runs.loc["investigate-a", "tokens"] == 2200


def test_year_scores():
    assert ev.year_scores({2020, 2021, 2022}, {2021, 2022, 2023}) == {
        "years_named": 3, "precision": 0.667, "recall": 0.667, "jaccard": 0.5}
    assert ev.year_scores(set(), {2021})["recall"] == 0.0


BRIEF = {
    "cluster_id": "FORD__EXPLORER__015", "run_id": "investigate-x",
    "affected_model_years": [2016, 2017],
    "claims": [{"text": "Owners report 12 cracked rear axle bolts.", "citations": ["C-1"]},
               {"text": "A 2020 recall covered the same bolt.", "citations": ["R-24V031000"]}],
    "evidence": {"C-1": {"type": "complaint", "text": "rear axle bolt snapped"},
                 "R-24V031000": {"type": "recall", "text": "rear axle bolt may fracture"},
                 "I-PE22001": {"type": "investigation", "subject": "Seat belt buckle"}},
}


def test_planted_mistakes_include_controls_and_three_kinds():
    planted = ev.plant_mistakes(BRIEF)
    kinds = [p["kind"] for p in planted]
    assert kinds.count("control") == 2
    wrong = next(p for p in planted if p["kind"] == "wrong number")
    assert "12" not in wrong["text"] and "43" in wrong["text"]           # 12 * 3 + 7
    assert all("2020" in p["text"] for p in planted if p["kind"] == "invented fact" and "recall covered" in p["text"])
    off = next(p for p in planted if p["kind"] == "off-topic record")
    assert off["citations"] == ["I-PE22001"] and "Seat belt" in off["text"]   # a record the brief didn't use
    assert sum(k == "invented fact" for k in kinds) == 2


def test_score_recalled_compares_three_methods():
    case = {"cluster_id": "FORD__EXPLORER__015", "campno": "24V031000", "min_model_year": 2015,
            "max_model_year": 2021, "recall_years": [2016, 2017, 2018]}
    s = ev.score_recalled(case, BRIEF, binomial_years={2016})
    assert s["recall_found"] and s["recall_cited"]
    assert s["investigator"]["precision"] == 1.0 and s["investigator"]["recall"] == 0.667
    assert s["binomial"]["years"] == [2016] and s["cluster_span"]["years_named"] == 7
    no_binomial = ev.score_recalled(case, BRIEF, binomial_years=set())
    assert no_binomial["binomial"]["years_named"] == 7                    # falls back to the span, like the back-test


def test_usage_cost():
    assert ev.usage_cost([("gpt-6.2-astra", 1_000_000, 10_000), ("openai/gpt-oss-20b", 9, 9)]) == pytest.approx(8.4)


def test_relevance_era_comes_from_the_run_id_in_utc():
    assert ev.after_relevance_fix("investigate-20261204T072850-cdd0ad")
    assert not ev.after_relevance_fix("investigate-20261202T060726-196753")
    assert not ev.after_relevance_fix("no-timestamp")


def test_judged_briefs_are_reused_not_paid_for_again(monkeypatch):
    calls = []
    monkeypatch.setattr(ev, "_judge", lambda s, u: calls.append(u) or {"results": [
        {"index": 0, "supported": True, "relevant": True, "note": "ok"}]})
    monkeypatch.setattr(ev, "_alert_context", lambda b: {})
    old = {**BRIEF, "run_id": "investigate-20261202T060726-aaaaaa"}
    new = {**BRIEF, "run_id": "investigate-20261204T080000-bbbbbb", "claims": BRIEF["claims"][:1]}
    previous = [{"run_id": old["run_id"], "cluster_id": "X", "era": "before relevance check", "claim": "c",
                 "cites_records": False, "supported": False, "relevant": True, "note": "earlier verdict"}]
    out = ev.judged_claims([old, new], previous)
    assert len(calls) == 1                                    # only the new brief went to the judge
    assert out["before relevance check"]["supported_rate"] == 0.0
    assert out["after relevance check"]["supported_rate"] == 1.0
