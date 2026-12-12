"""Shared test guards."""
from __future__ import annotations

import pytest


@pytest.fixture
def no_real_agents(monkeypatch):
    """Make any real agent run, review decision or Ask call fail at once, so an API test can never reach
    Snowflake or an LLM by accident (a test that needs one patches in its own fake after this)."""
    from vroomcheck.agents import ask, graph, investigator, review, supervisor
    from vroomcheck.services import queries

    def refuse(name):
        def _refuse(*a, **kw):
            raise AssertionError(f"test tried to call the real {name}; patch in a fake")
        return _refuse

    for mod, name in [(investigator, "investigate"), (graph, "generate_brief"), (supervisor, "supervise"),
                      (review, "decide"), (ask, "ask"), (ask, "rerun_sql"), (queries, "save_review")]:
        monkeypatch.setattr(mod, name, refuse(f"{mod.__name__}.{name}"))
