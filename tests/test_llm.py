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
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")          # never the real key from a local .env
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


@pytest.fixture
def with_openai(groq_only, monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(config, "OPENAI_MODEL", "gpt-6.2-sol")
    monkeypatch.setattr(config, "OPENAI_ROLES", ["plan", "draft"])


def test_openai_goes_first_for_planning_and_writing_only(with_openai):
    assert llm.candidates("plan")[0] == ("openai", "gpt-6.2-sol")
    assert llm.candidates("draft")[:2] == [("openai", "gpt-6.2-sol"), ("groq", "openai/gpt-oss-120b")]
    verify = llm.candidates("verify")
    assert verify[0] == ("groq", "openai/gpt-oss-20b") and ("openai", "gpt-6.2-sol") in verify   # a backup there


class _Resp:
    def __init__(self, status, payload, headers=None):
        self.status_code, self._payload = status, payload
        self.headers = {"content-type": "application/json", **(headers or {})}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_openai_call_sends_reasoning_effort_not_temperature(with_openai, monkeypatch):
    sent = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.update(json)
        return _Resp(200, {"choices": [{"message": {"content": '{"ok": true}'}}],
                           "usage": {"prompt_tokens": 120, "completion_tokens": 30}})

    monkeypatch.setattr(llm.requests, "post", fake_post)
    llm.take_usage()
    assert llm.chat_json("s", "u", temperature=0.2, role="plan") == {"ok": True}
    assert "temperature" not in sent and sent["reasoning_effort"] == config.REASONING_EFFORT_PLAN
    assert sent["response_format"] == {"type": "json_object"} and llm.last_model() == "gpt-6.2-sol"
    assert llm.take_usage() == (120, 30)


def test_used_up_openai_credit_falls_straight_to_groq(with_openai, monkeypatch):
    posts = []

    def fake_post(url, json=None, headers=None, timeout=None):
        posts.append(json["model"])
        return _Resp(429, {"error": {"code": "insufficient_quota", "message": "quota"}})

    monkeypatch.setattr(llm.requests, "post", fake_post)
    monkeypatch.setitem(llm._CALLERS, "groq", lambda model, *a: {"ok": "groq"})
    assert llm.chat_json("s", "u", role="draft") == {"ok": "groq"}
    assert posts == ["gpt-6.2-sol"]                     # tried once, no waiting or retries


def test_malformed_reply_is_retried_once_on_the_same_model(groq_only, monkeypatch):
    calls = []

    def fake(model, *a):
        calls.append(model)
        if len(calls) == 1:
            raise llm._Malformed("json_validate_failed")
        return {"ok": True}

    monkeypatch.setitem(llm._CALLERS, "groq", fake)
    assert llm.chat_json("s", "u", role="draft") == {"ok": True}
    assert calls == ["openai/gpt-oss-120b", "openai/gpt-oss-120b"]


def test_malformed_twice_moves_to_the_next_model(groq_only, monkeypatch):
    calls = []

    def fake(model, *a):
        calls.append(model)
        if model.endswith("120b"):
            raise llm._Malformed("tool_use_failed")
        return {"ok": True}

    monkeypatch.setitem(llm._CALLERS, "groq", fake)
    assert llm.chat_json("s", "u", role="draft") == {"ok": True}
    assert calls == ["openai/gpt-oss-120b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]


def test_text_that_is_not_json_counts_as_malformed():
    assert llm._parse_json('Sure! {"a": 1}') == {"a": 1}
    with pytest.raises(llm._Malformed):
        llm._parse_json("I can't answer that in JSON")


def test_groq_400_json_validate_failed_is_malformed(groq_only, monkeypatch):
    import groq
    import httpx

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(400, request=req, json={"error": {"code": "json_validate_failed", "message": "bad json"}})
    err = groq.BadRequestError("Error code: 400 - json_validate_failed", response=resp,
                               body={"error": {"code": "json_validate_failed"}})

    class FakeCompletions:
        def create(self, **kw):
            raise err

    class FakeClient:
        def __init__(self, **kw):
            self.chat = type("C", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(groq, "Groq", FakeClient)
    with pytest.raises(llm._Malformed):
        llm._call_groq("openai/gpt-oss-120b", "s", "u", 0.1)


def test_gemini_gives_up_sooner():
    assert config.GEMINI_TIMEOUT_SECONDS <= 60
