"""LLM client: per-role models, waiting out rate limits and falling back. No API calls are made."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck import config  # noqa: E402
from vroomcheck.agents import llm  # noqa: E402


@pytest.fixture
def groq_only(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(config, "GROQ_FAST_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def test_roles_use_their_own_model_first(groq_only):
    assert llm.candidates("draft")[0] == ("groq", "openai/gpt-oss-120b")
    assert llm.candidates("verify")[0] == ("groq", "openai/gpt-oss-20b")
    assert len(llm.candidates("draft")) == 2          # the other Groq model is the fallback


def test_role_override_goes_first(groq_only, monkeypatch):
    monkeypatch.setenv("VC_MODEL_PLAN", "groq:qwen/qwen3.8-27b")
    assert llm.candidates("plan")[0] == ("groq", "qwen/qwen3.8-27b")


def test_short_rate_limit_waits_and_retries_same_model(groq_only, monkeypatch):
    calls = []

    def fake(model, *a):
        calls.append(model)
        if len(calls) == 1:
            raise llm._RateLimited(2.0)
        return {"ok": True}

    monkeypatch.setitem(llm._CALLERS, "groq", fake)
    assert llm.chat_json("s", "u", role="draft") == {"ok": True}
    assert calls == ["openai/gpt-oss-120b", "openai/gpt-oss-120b"]


def test_long_rate_limit_moves_to_the_next_model(groq_only, monkeypatch):
    calls = []

    def fake(model, *a):
        calls.append(model)
        if model.endswith("120b"):
            raise llm._RateLimited(600)
        return {"ok": True}

    monkeypatch.setitem(llm._CALLERS, "groq", fake)
    assert llm.chat_json("s", "u", role="draft") == {"ok": True}
    assert calls == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"] and llm.last_model() == "openai/gpt-oss-20b"


def test_all_models_limited_raises(groq_only, monkeypatch):
    def fake(model, *a):
        raise llm._RateLimited(600)

    monkeypatch.setitem(llm._CALLERS, "groq", fake)
    with pytest.raises(llm.LLMUnavailable):
        llm.chat_json("s", "u", role="verify")


def test_retry_after_parsing():
    assert llm._retry_after({"retry-after": "3"}) == 3
    assert llm._retry_after({"x-ratelimit-reset-tokens": "7.66s"}) == pytest.approx(7.66)
    assert llm._retry_after({"x-ratelimit-reset-requests": "2m59.5s"}) == pytest.approx(179.5)


def test_reasoning_effort_only_for_gpt_oss():
    assert "reasoning_effort" in llm._groq_kwargs("openai/gpt-oss-20b")
    assert llm._groq_kwargs("qwen/qwen3.8-27b") == {}


def test_gemini_backs_up_groq_with_two_models(groq_only, monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test")
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setattr(config, "GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")
    assert llm.candidates("draft")[2:] == [("gemini", "gemini-3.8-flash"), ("gemini", "gemini-3.6-flash")]


def test_busy_gemini_model_is_skipped(groq_only, monkeypatch):
    import requests

    monkeypatch.setattr(config, "GEMINI_API_KEY", "test")
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setattr(config, "GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    calls = []

    def fake(model, *a):
        calls.append(model)
        if model == "gemini-3.8-flash":
            raise requests.HTTPError("503 Server Error: high demand")
        return {"ok": True}

    monkeypatch.setitem(llm._CALLERS, "gemini", fake)
    assert llm.chat_json("s", "u", role="draft") == {"ok": True}
    assert calls == ["gemini-3.8-flash", "gemini-3.6-flash"]
