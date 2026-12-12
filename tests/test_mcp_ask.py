"""MCP tools ask_vroomcheck, review_queue and evaluation_summary, with a fake ask() and data (no keys)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_server import server  # noqa: E402
from vroomcheck.agents import ask as ask_mod  # noqa: E402


def fake_ask(question):
    return {"sql": "SELECT n FROM vroomcheck.ml.x LIMIT 200", "columns": ["n"], "rows": [[i] for i in range(120)],
            "answer": "There are 120 rows.", "run_id": "ask-test", "explanation": "x", "attempts": 2,
            "status": "answered"}


def test_ask_vroomcheck_returns_the_answer_with_its_sql(monkeypatch):
    monkeypatch.setattr(ask_mod, "ask", fake_ask)
    out = server.ask_vroomcheck("How many?")
    assert set(out) == {"answer", "status", "sql", "columns", "rows", "rows_total", "attempts", "run_id"}
    assert out["answer"] == "There are 120 rows." and out["sql"].startswith("SELECT")
    assert out["status"] == "answered" and out["attempts"] == 2 and out["run_id"] == "ask-test"
    assert len(out["rows"]) == 50 and out["rows_total"] == 120
    json.dumps(out)                                     # what an MCP client receives must be plain JSON


def test_ask_vroomcheck_passes_a_refusal_through(monkeypatch):
    monkeypatch.setattr(ask_mod, "ask", lambda q: {"sql": None, "columns": [], "rows": [], "answer": ask_mod.REFUSED_MESSAGE,
                                                    "run_id": "ask-r", "explanation": "", "attempts": 1, "status": "refused"})
    out = server.ask_vroomcheck("Delete every complaint")
    assert out["status"] == "refused" and out["sql"] is None and out["rows"] == []


def test_ask_vroomcheck_docstring_explains_the_guardrails():
    doc = server.ask_vroomcheck.__doc__
    for phrase in ("one SELECT", "MARTS and ML", "200 rows", "read-only"):
        assert phrase in doc


def test_review_queue_lists_only_waiting_briefs(monkeypatch):
    df = pd.DataFrame([{"run_id": "a", "cluster_id": "A", "review_status": "waiting", "title": "t1"},
                       {"run_id": "b", "cluster_id": "B", "review_status": "approved", "title": "t2"},
                       {"run_id": "c", "cluster_id": "C", "review_status": "waiting", "title": None}])
    monkeypatch.setattr(server.q, "review_queue", lambda limit=30: df)
    out = server.review_queue(10)
    assert [r["run_id"] for r in out] == ["a", "c"] and out[1]["title"] is None


@pytest.fixture
def eval_file(tmp_path, monkeypatch):
    path = tmp_path / "eval_results.json"
    monkeypatch.setattr(server, "EVAL_RESULTS", path)
    return path


def test_evaluation_summary_reads_the_headline_numbers(eval_file):
    eval_file.write_text(json.dumps({
        "generated_at": "2026-12-04T08:26:03+00:00",
        "judged_claims": {"judge_model": "judge", "after relevance check": {"supported_rate": 0.98, "relevant_rate": 1.0},
                          "before relevance check": {"supported_rate": 0.5, "relevant_rate": 0.44}},
        "verifier_catch": {"rows": [], "OpenAI verifier": {"catch_rate": 1.0, "false_rejection_rate": 0.05}},
        "recalled_alerts": {"sample": 8, "recall_found_rate": 0.625},
        "recalled_alerts_before": {"sample": 8, "recall_found_rate": 0.25},
        "cost_speed": {"openai": {"mean_cost": 0.101, "median_seconds": 73}}}), encoding="utf-8")
    out = server.evaluation_summary()
    assert out["claims_supported_rate"] == 0.98 and out["claims_supported_rate_before"] == 0.5
    assert out["planted_mistakes_caught_rate"] == 1.0
    assert (out["recalled_alerts_recall_found"], out["recalled_alerts_recall_found_before"]) == (5, 2)
    assert out["investigation_mean_cost_dollars"] == 0.101 and out["investigation_median_seconds"] == 73


def test_evaluation_summary_without_a_file(eval_file):
    assert "error" in server.evaluation_summary()


def test_get_defect_brief_never_starts_an_investigation(monkeypatch):
    from vroomcheck.agents import graph

    def refuse(cid):
        raise AssertionError("the MCP tool must not write a brief")

    monkeypatch.setattr(graph, "generate_brief", refuse)
    monkeypatch.setattr(server.q, "load_brief", lambda cid: None)
    out = server.get_defect_brief("KIA__SELTOS__003")
    assert out["brief"] is None and "from the Vroomcheck site" in out["note"]
    monkeypatch.setattr(server.q, "load_brief", lambda cid: {"run_id": "investigate-1", "title": "t", "evidence": {}})
    monkeypatch.setattr(server.q, "latest_review", lambda run_id: None)
    out = server.get_defect_brief("KIA__SELTOS__003")
    assert out["title"] == "t" and "evidence" not in out and out["review"]["published"] is False
