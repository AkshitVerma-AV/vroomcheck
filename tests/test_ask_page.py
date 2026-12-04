"""The Ask Vroomcheck page, run headless with Streamlit's AppTest: a fake ask() and run log, no keys."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import ask_page  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from vroomcheck.agents import ask as asker  # noqa: E402

SCRIPT = f"""
import sys
sys.path.insert(0, {str(ROOT / "app")!r})
from ask_page import render
render()
"""
PAST = {"run_id": "ask-past", "question": "How many fire complaints for the 2021 Ford Explorer?", "status": "answered",
        "answer": "5 complaints report a fire.", "sql": "select 5 as n", "explanation": "", "attempts": 1,
        "asked_at": "2026-12-04 10:00", "tokens": 2400, "columns": [], "rows": []}


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def fake_ask(question):
        calls.append(question)
        if "delete" in question.lower():
            return {"sql": None, "columns": [], "rows": [], "answer": asker.REFUSED_MESSAGE, "run_id": "ask-2",
                    "explanation": "", "attempts": 1, "status": "refused"}
        return {"sql": "SELECT make, n FROM vroomcheck.ml.x LIMIT 200", "columns": ["make", "n"],
                "rows": [["KIA", 697], ["FORD", 635]], "answer": "KIA has 697 and FORD 635.", "run_id": "ask-1",
                "explanation": "Counts fire complaints by make.", "attempts": 1, "status": "answered"}

    monkeypatch.setattr(asker, "ask", fake_ask)
    monkeypatch.setattr(asker, "recent_runs", lambda limit=10: [PAST])
    monkeypatch.setattr(asker.llm, "active_provider", lambda: "openai")
    monkeypatch.setattr(asker.llm, "candidates", lambda role: [("openai", "gpt-6.2-sol")])
    ask_page._recent.clear()
    return calls


def _run(app: AppTest, question: str) -> AppTest:
    app.text_input(key="ask_q").set_value(question)
    app.button[[b.label for b in app.button].index("Ask")].click()
    return app.run(timeout=30)


def _markdown(app: AppTest) -> str:
    return " ".join(m.value for m in app.markdown)


def test_answer_table_sql_and_guardrails(fake):
    app = _run(AppTest.from_string(SCRIPT).run(timeout=30), "Top 3 makes by fire complaints")
    assert not app.exception
    assert "KIA has 697 and FORD 635." in _markdown(app)
    assert list(app.dataframe[0].value.columns) == ["make", "n"]
    assert any("Guardrails: one SELECT" in c.value for c in app.caption)
    assert any("SELECT make, n" in c.value for c in app.code)
    assert fake == ["Top 3 makes by fire complaints"]


def test_repeated_question_does_not_call_the_llm_again(fake):
    app = _run(AppTest.from_string(SCRIPT).run(timeout=30), "Top 3 makes by fire complaints")
    app = _run(app, "  top 3 makes by FIRE complaints ")
    assert fake == ["Top 3 makes by fire complaints"]
    assert any("from this session, no LLM call" in c.value for c in app.caption)


def test_delete_question_is_shown_as_refused(fake):
    app = _run(AppTest.from_string(SCRIPT).run(timeout=30), "Delete all complaints about the Ford F-150")
    assert "only reads data" in _markdown(app)
    assert not app.dataframe


def test_recent_question_replays_from_the_log(fake):
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    app.button(key="ask_recent_ask-past").click()
    app = app.run(timeout=30)
    assert "5 complaints report a fire." in _markdown(app)
    assert any("from the run log, no LLM call" in c.value for c in app.caption)
    assert fake == []


def test_without_an_llm_key_the_page_says_so(fake, monkeypatch):
    monkeypatch.setattr(asker.llm, "active_provider", lambda: "offline")
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    assert any("needs an LLM key" in w.value for w in app.warning)
    assert app.button[[b.label for b in app.button].index("Ask")].disabled
