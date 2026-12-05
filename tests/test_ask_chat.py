"""The chat view of Ask Vroomcheck (the new dashboard), run headless with AppTest: a fake ask() and run log, no keys."""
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
render(chat=True)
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


def _ask(app: AppTest, question: str) -> AppTest:
    app.chat_input[0].set_value(question)
    return app.run(timeout=30)


def _markdown(app: AppTest) -> str:
    return " ".join(m.value for m in app.markdown)


def test_a_question_becomes_a_user_and_an_assistant_message(fake):
    app = _ask(AppTest.from_string(SCRIPT).run(timeout=30), "Top 3 makes by fire complaints")
    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    text = _markdown(app)
    assert "Top 3 makes by fire complaints" in text and "KIA has 697 and FORD 635." in text
    assert "<th>make</th>" in text and "<td>KIA</td>" in text and "<td>697</td>" in text   # a small result is a styled table
    assert any("SELECT make, n" in c.value for c in app.code)
    assert fake == ["Top 3 makes by fire complaints"]


def test_asking_the_same_thing_again_does_not_call_the_llm_again(fake):
    app = _ask(AppTest.from_string(SCRIPT).run(timeout=30), "Top 3 makes by fire complaints")
    app = _ask(app, "  top 3 makes by FIRE complaints ")
    assert fake == ["Top 3 makes by fire complaints"]
    assert "answered earlier in this chat, no LLM call" in _markdown(app)


def test_a_request_to_change_data_is_refused_in_the_chat(fake):
    app = _ask(AppTest.from_string(SCRIPT).run(timeout=30), "Delete all complaints about the Ford F-150")
    assert "only reads data" in _markdown(app)
    assert not app.dataframe


def test_an_earlier_question_replays_from_the_log(fake):
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    app.button(key="ask_recent_ask-past").click()
    app = app.run(timeout=30)
    assert "5 complaints report a fire." in _markdown(app)
    assert "from the run log, no LLM call" in _markdown(app)
    assert fake == []


def test_without_an_llm_key_the_chat_says_so_and_cannot_send(fake, monkeypatch):
    monkeypatch.setattr(asker.llm, "active_provider", lambda: "offline")
    app = AppTest.from_string(SCRIPT).run(timeout=30)
    assert any("needs an LLM key" in w.value for w in app.warning)
    assert app.chat_input[0].disabled
