"""LLM client for the agents: OpenAI, Groq (gpt-oss) and Gemini, always returning JSON.

Each agent asks for a *role*, and each role has its own model:

    plan    planning agents (Investigator, Supervisor)   openai gpt-6.2-sol   (groq gpt-oss-120b without a key)
    draft   writing the brief                            openai gpt-6.2-sol   (groq gpt-oss-120b without a key)
    verify  checking claims against evidence             openai gpt-6.2-sol   (groq gpt-oss-20b without a key)

OpenAI is used first for the roles in VC_OPENAI_ROLES (plan, draft, verify: the free gpt-oss-20b missed an
off-topic citation that Sol rejected); a role left out of the list keeps it as a paid backup after Groq. Without OPENAI_API_KEY everything runs on the free
Groq and Gemini models as before.

Groq counts rate limits per model, so splitting the work across two models roughly doubles the free
daily budget. A role can be pointed anywhere with VC_MODEL_<ROLE>=provider:model, for example
VC_MODEL_PLAN=gemini:gemini-3.8-flash.

On a rate limit the client waits as long as Groq asks (up to VC_LLM_MAX_WAIT_SECONDS) and retries,
then moves on to the next model in the role's fallback list (the other Groq model, then Gemini 3.8 Flash,
then Gemini 3.6 Flash). A busy model (Gemini's 503) is skipped straight away. A malformed reply (Groq's 400
json_validate_failed / tool_use_failed, or text that isn't JSON) is retried once on the same model before moving
on, since it is usually a one-off; Gemini gives up after VC_GEMINI_TIMEOUT_SECONDS (45 s) instead of 120 s.
With no API key at all the provider is `offline` and the agents use deterministic templates.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time

import requests

from vroomcheck import config

log = logging.getLogger(__name__)
_local = threading.local()
ROLES = ("plan", "draft", "verify")


class LLMUnavailable(RuntimeError):
    """Every model for a role was rate-limited or failed."""


class _RateLimited(Exception):
    def __init__(self, wait: float):
        self.wait = wait


class _Malformed(Exception):
    """The model answered, but not with usable JSON: worth one retry on the same model."""


# Groq's 400 codes for a reply that broke the JSON format or called a tool that doesn't exist
_MALFORMED_CODES = ("json_validate_failed", "tool_use_failed")


# ---------------------------------------------------------------- token accounting
def _add_usage(tokens_in: int, tokens_out: int) -> None:
    _local.tin = getattr(_local, "tin", 0) + int(tokens_in or 0)
    _local.tout = getattr(_local, "tout", 0) + int(tokens_out or 0)


def take_usage() -> tuple[int, int]:
    """Tokens (in, out) used by LLM calls on this thread since the last call; resets the counters."""
    tin, tout = getattr(_local, "tin", 0), getattr(_local, "tout", 0)
    _local.tin = _local.tout = 0
    return tin, tout


def last_model() -> str:
    """The model that answered the most recent call on this thread (after any fallback)."""
    return getattr(_local, "last_model", None) or model_name()


# ---------------------------------------------------------------- model selection
def _has_key(provider: str) -> bool:
    return bool({"groq": config.GROQ_API_KEY, "gemini": config.GEMINI_API_KEY,
                 "openai": config.OPENAI_API_KEY}.get(provider))


def active_provider() -> str:
    p = config.LLM_PROVIDER.lower()
    if p in ("groq", "gemini", "openai") and _has_key(p):
        return p
    for p in ("groq", "openai", "gemini"):
        if _has_key(p):
            return p
    return "offline"


def candidates(role: str = "draft") -> list[tuple[str, str]]:
    """(provider, model) pairs to try for a role, best first; only providers with a key are kept."""
    override = os.getenv(f"VC_MODEL_{role.upper()}", "")
    primary = config.GROQ_FAST_MODEL if role == "verify" else config.GROQ_MODEL
    other = config.GROQ_MODEL if role == "verify" else config.GROQ_FAST_MODEL
    gemini = [("gemini", config.GEMINI_MODEL), ("gemini", config.GEMINI_FALLBACK_MODEL)]
    openai_ = [("openai", config.OPENAI_MODEL)]
    if role in config.OPENAI_ROLES:          # paid model first where quality matters most
        order = [*openai_, ("groq", primary), ("groq", other), *gemini]
    else:                                    # elsewhere it is a reliable backup before Gemini
        order = [("groq", primary), ("groq", other), *openai_, *gemini]
    if config.LLM_PROVIDER.lower() == "gemini":
        order = [*gemini, ("groq", primary), ("groq", other), *openai_]
    if ":" in override:
        order.insert(0, tuple(override.split(":", 1)))
    seen, out = set(), []
    for prov, model in order:
        if _has_key(prov) and (prov, model) not in seen:
            seen.add((prov, model))
            out.append((prov, model))
    return out


def hit_ai_limit(brief: dict | None) -> bool:
    """True when no AI model could answer during a run (every provider at its usage limit or down), so the
    brief was finished from a template instead of by the AI."""
    b = brief or {}
    return any("LLM unavailable" in str(b.get(k) or "") for k in ("generated_by", "stop_reason", "planned_by",
                                                                   "verified_by", "draft_model"))


def model_name(role: str = "draft") -> str:
    c = candidates(role)
    return c[0][1] if c else "template"


# ---------------------------------------------------------------- providers
def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0) if m else text)
    except ValueError as e:
        raise _Malformed(f"reply was not valid JSON ({e})") from e


def _effort(role: str) -> str:
    """Hidden-reasoning effort for a role: the plan role thinks harder, drafting and checking stay quick."""
    return config.REASONING_EFFORT_PLAN if role == "plan" else config.REASONING_EFFORT


def _groq_kwargs(model: str, effort: str | None = None) -> dict:
    # gpt-oss models think before answering; that hidden reasoning counts against the token limits
    if not model.startswith("openai/gpt-oss"):
        return {}
    return {"reasoning_effort": effort or getattr(_local, "effort", None) or config.REASONING_EFFORT}


def _call_groq(model: str, system: str, user: str, temperature: float) -> dict:
    import groq

    client = groq.Groq(api_key=config.GROQ_API_KEY, max_retries=0, timeout=120)
    try:
        resp = client.chat.completions.create(
            model=model, temperature=temperature, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **_groq_kwargs(model))
    except groq.RateLimitError as e:
        raise _RateLimited(_retry_after(e.response.headers if e.response is not None else {})) from e
    except groq.APIStatusError as e:
        if e.status_code == 413:            # request bigger than the per-minute token allowance
            raise _RateLimited(60) from e
        code = str(getattr(e, "code", "") or "")
        if e.status_code == 400 and (code in _MALFORMED_CODES or any(c in str(e) for c in _MALFORMED_CODES)):
            raise _Malformed(code or "malformed reply") from e
        raise
    if getattr(resp, "usage", None):
        _add_usage(resp.usage.prompt_tokens, resp.usage.completion_tokens)
    return _parse_json(resp.choices[0].message.content)


def _call_gemini(model: str, system: str, user: str, temperature: float) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"}}
    r = requests.post(url, json=body, headers={"x-goog-api-key": config.GEMINI_API_KEY},
                      timeout=config.GEMINI_TIMEOUT_SECONDS)
    if r.status_code == 429:
        raise _RateLimited(_retry_after(r.headers))
    r.raise_for_status()
    data = r.json()
    u = data.get("usageMetadata", {})
    _add_usage(u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0))
    return _parse_json(data["candidates"][0]["content"]["parts"][0]["text"])


class _OutOfCredit(RuntimeError):
    """The OpenAI prepaid credit is used up: move straight to the free models, never wait or retry."""


def _call_openai(model: str, system: str, user: str, temperature: float) -> dict:
    body = {"model": model, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if model.startswith(("gpt-6", "o")):
        # reasoning models: they accept a reasoning effort but reject any temperature except the default
        body["reasoning_effort"] = getattr(_local, "effort", None) or config.REASONING_EFFORT
    else:
        body["temperature"] = temperature
    r = requests.post("https://api.openai.com/v1/chat/completions", json=body, timeout=120,
                      headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"})
    if r.status_code == 429:
        err = (r.json().get("error") or {}) if r.headers.get("content-type", "").startswith("application/json") else {}
        if err.get("code") == "insufficient_quota":
            raise _OutOfCredit("OpenAI credit used up")
        raise _RateLimited(_retry_after(r.headers))
    r.raise_for_status()
    data = r.json()
    u = data.get("usage") or {}
    _add_usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))   # completion includes reasoning
    return _parse_json(data["choices"][0]["message"]["content"])


_CALLERS = {"groq": _call_groq, "gemini": _call_gemini, "openai": _call_openai}


def _retry_after(headers) -> float:
    """Seconds the provider asks us to wait ('retry-after', or Groq's '7.66s' / '2m59.5s' reset values)."""
    def parse(v: str) -> float | None:
        v = str(v).strip()
        try:
            return float(v)
        except ValueError:
            m = re.fullmatch(r"(?:(\d+)m)?([\d.]+)s", v)
            return int(m.group(1) or 0) * 60 + float(m.group(2)) if m else None

    for h in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        v = headers.get(h) if headers else None
        if v and (s := parse(v)) is not None:
            return s
    return 10.0


# ---------------------------------------------------------------- public API
def chat_json(system: str, user: str, temperature: float = 0.1, role: str = "draft") -> dict:
    """Ask the role's model for a JSON object, waiting out short rate limits and falling back to the
    next model when a limit is long or a model fails. Raises LLMUnavailable if none can answer."""
    tried = []
    _local.effort = _effort(role)
    for provider, model in candidates(role):
        for attempt in range(3):
            try:
                out = _CALLERS[provider](model, system, user, temperature)
                _local.last_model = model
                return out
            except _RateLimited as rl:
                if rl.wait > config.LLM_MAX_WAIT_SECONDS or attempt == 2:
                    log.warning("%s rate-limited (asks %.0fs); trying the next model", model, rl.wait)
                    break
                log.info("%s rate-limited; waiting %.1fs", model, rl.wait)
                time.sleep(rl.wait + 0.5)
            except _Malformed as e:
                if attempt == 0:                # usually a one-off: ask the same model once more
                    log.info("%s sent a malformed reply (%s); retrying once", model, e)
                    continue
                log.warning("%s sent a malformed reply again (%s); trying the next model", model, e)
                break
            except Exception as e:
                log.warning("%s failed (%s); trying the next model", model, e)
                break
        tried.append(model)
    raise LLMUnavailable(f"no model could answer for role '{role}' (tried {', '.join(tried) or 'none'})")
