"""Agent tools: input checks, error handling, logging and tool schemas. No warehouse, Pinecone or
LLM needed (database calls are replaced with fakes)."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.agents import runlog, tools  # noqa: E402


def test_every_tool_has_a_spec_matching_its_signature():
    specs = {s["function"]["name"]: s["function"] for s in tools.TOOL_SPECS}
    assert set(specs) == set(tools.TOOLS) and len(specs) == 7
    for name, fn in tools.TOOLS.items():
        params = set(inspect.signature(fn).parameters)
        props = set(specs[name]["parameters"]["properties"])
        assert props == params, name
        assert set(specs[name]["parameters"].get("required", [])) <= params
        assert specs[name]["description"]


@pytest.mark.parametrize("args,msg", [
    ({"cluster_id": "tacoma"}, "MAKE__MODEL__NNN"),
    ({"cluster_id": ""}, "required"),
])
def test_bad_cluster_ids_are_rejected_with_a_hint(args, msg):
    out = tools.call_tool("affected_model_years", args)
    assert msg in out["error"]


def test_year_and_k_are_validated_and_capped():
    with pytest.raises(tools.ToolError):
        tools._year("next year", "year_from")
    with pytest.raises(tools.ToolError):
        tools._year(1850, "year_from")
    assert tools._k(500, 5) == tools.MAX_ROWS and tools._k(None, 5) == 5


def test_unknown_tool_and_unknown_argument_return_errors():
    assert "unknown tool" in tools.call_tool("delete_everything", {})["error"]
    assert "invalid arguments" in tools.call_tool("harm_counts", {"colour": "red"})["error"]


def test_harm_counts_formats_ids_for_citation(monkeypatch):
    monkeypatch.setattr(tools, "_rows", lambda sql, params=None: [
        {"complaints": 10, "crashes": 2, "fires": 1, "injured": 3, "deaths": 0, "examples": '["111", "222"]'}])
    out = tools.call_tool("harm_counts", {"make": "ford", "model": "explorer", "model_year": 2017})
    assert out["example_ids"] == ["C-111", "C-222"] and out["scope"] == "2017 FORD EXPLORER"


def test_calls_are_logged_under_the_current_run(monkeypatch):
    logged = []
    monkeypatch.setattr(runlog, "log_step", lambda run_id, agent, **kw: logged.append((run_id, agent, kw)))
    token = runlog.CURRENT_RUN.set("inv-test")
    try:
        tools.call_tool("affected_model_years", {"cluster_id": "bad"})
    finally:
        runlog.CURRENT_RUN.reset(token)
    run_id, agent, kw = logged[0]
    assert (run_id, agent, kw["tool"], kw["status"]) == ("inv-test", "tool", "affected_model_years", "bad_input")
