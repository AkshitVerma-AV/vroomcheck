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
    assert set(specs) == set(tools.TOOLS) and len(specs) == 8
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


def _recall_rows():
    return [{"campno": "25V099000", "recall_date": "2025-02-17", "component_tops": "ENGINE",
             "potentially_affected": 1000.0, "defect_summary": "piston oil rings may be faulty",
             "consequence_summary": "engine damage and stalling", "years": [2021, 2022]},
            {"campno": "20V750000", "recall_date": "2020-12-02", "component_tops": "ELECTRICAL SYSTEM",
             "potentially_affected": None, "defect_summary": "an engine compartment fire can occur",
             "consequence_summary": "fire", "years": [2015]}]


def test_vehicle_recalls_ranks_by_defect_and_consequence_with_a_component_bonus(monkeypatch):
    import numpy as np

    from vroomcheck.detection import embed

    seen = []
    monkeypatch.setattr(tools, "_rows", lambda sql, params=None: seen.append(sql) or _recall_rows())

    def fake_embed(texts):
        # query -> [1, 0]; the piston-ring recall (with its consequence) is close, the fire one far
        return np.array([[1.0, 0.0] if "stall" in t and "piston" not in t else
                         [0.8, 0.6] if "piston" in t else [0.1, 0.99] for t in texts])

    monkeypatch.setattr(embed, "embed_texts", fake_embed)
    out = tools.vehicle_recalls("kia", "soul", 2015, 2022, query="engine stalls", component="ENGINE")
    assert [r["id"] for r in out["recalls"]] == ["R-25V099000"]          # the fire recall falls below the cut-off
    assert out["recalls"][0]["similarity"] == 0.85                          # 0.80 + 0.05 for the matching component
    assert out["recalls"][0]["model_years"] == [2021, 2022] and out["recalls"][0]["makes"] == "KIA"
    assert "component_top = ?" not in seen[0]                               # the component no longer filters


def test_vehicle_recalls_says_when_no_recall_covers_the_failure(monkeypatch):
    import numpy as np

    from vroomcheck.detection import embed

    monkeypatch.setattr(tools, "_rows", lambda sql, params=None: _recall_rows())
    monkeypatch.setattr(embed, "embed_texts", lambda texts: np.array([[1.0, 0.0]] + [[0.0, 1.0]] * (len(texts) - 1)
                                                                     if len(texts) == 1 else [[0.0, 1.0]] * len(texts)))
    out = tools.vehicle_recalls("TOYOTA", "TACOMA", 2015, 2026, query="door handle breaks")
    assert out["recalls"] == [] and "no recall covers it yet" in out["note"]
    monkeypatch.setattr(tools, "_rows", lambda sql, params=None: [])
    assert "no recalls on record" in tools.vehicle_recalls("TOYOTA", "TACOMA", 2015, 2026)["note"]
