"""The agent run log records one row per step and never breaks an agent. No warehouse needed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck import config  # noqa: E402
from vroomcheck.agents import graph, runlog  # noqa: E402


class _FakeCon:
    def __init__(self, fail=False):
        self.rows, self.fail = [], fail

    def execute(self, sql, params=None):
        if self.fail:
            raise RuntimeError("insert privilege missing")
        self.rows.append(params)


@pytest.fixture
def fake_log(monkeypatch):
    con = _FakeCon()
    monkeypatch.setattr(config, "BACKEND", "snowflake")
    monkeypatch.setattr(runlog, "_connection", lambda: con)
    return con


def test_steps_are_numbered_within_a_run(fake_log):
    rid = runlog.new_run_id("test")
    runlog.log_step(rid, "signal_agent", input={"cluster_id": "X"})
    runlog.log_step(rid, "retrieval_agent", tool="warehouse", seconds=1.234)
    assert [r[2] for r in fake_log.rows] == [1, 2]
    run_id, agent, _, tool, inp, *_ , seconds, status, error = fake_log.rows[1]
    assert (run_id, agent, tool, seconds, status, error) == (rid, "retrieval_agent", "warehouse", 1.234, "ok", None)
    assert json.loads(fake_log.rows[0][4]) == {"cluster_id": "X"}


def test_step_context_logs_errors_and_reraises(fake_log):
    rid = runlog.new_run_id("test")
    with pytest.raises(ValueError):
        with runlog.step(rid, "drafting_agent", tool="llm"):
            raise ValueError("model timed out")
    assert fake_log.rows[0][9] == "error" and "model timed out" in fake_log.rows[0][10]


def test_logging_failure_never_breaks_the_agent(monkeypatch):
    monkeypatch.setattr(config, "BACKEND", "snowflake")
    monkeypatch.setattr(runlog, "_connection", lambda: _FakeCon(fail=True))
    assert runlog.log_step(runlog.new_run_id("test"), "verifier_agent") == 1


def test_graph_nodes_log_one_row_each(fake_log):
    node = graph._logged("signal_agent", lambda state: {"trace": ["signal_agent: cluster X size=10"]})
    node({"run_id": "brief-test", "cluster_id": "X"})
    assert fake_log.rows[0][:4] == ["brief-test", "signal_agent", 1, "warehouse"]
    assert fake_log.rows[0][5] == "signal_agent: cluster X size=10"
