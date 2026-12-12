"""API settings, read from the environment (or .env, which vroomcheck.config loads).

    VROOMCHECK_API_KEYS        comma-separated keys a client must send in the X-API-Key header.
                               With none set, every protected endpoint answers 503: the API never runs open.
    VC_API_ASK_PER_HOUR        Ask Vroomcheck questions per key per hour (each is one paid LLM call chain)
    VC_API_RUNS_PER_HOUR       investigations, quick briefs, Supervisor runs and send-backs per key per hour
    VC_API_JOB_WORKERS         agent jobs that may run at the same time on this server
    VC_API_CORS_ORIGINS        comma-separated browser origins allowed to call the API (none needed for
                               Streamlit, which calls it from its server, not from the visitor's browser)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from vroomcheck import config  # noqa: F401  (loads .env before the settings below are read)


def _list(name: str) -> list[str]:
    return [v.strip() for v in os.getenv(name, "").split(",") if v.strip()]


@dataclass
class Settings:
    api_keys: list[str] = field(default_factory=lambda: _list("VROOMCHECK_API_KEYS"))
    # Hourly limits per API key: 0 (the default) means no limit. The project has no outside users yet;
    # set them before opening the site to the public (each investigation costs about $0.11 on OpenAI).
    ask_per_hour: int = field(default_factory=lambda: int(os.getenv("VC_API_ASK_PER_HOUR", "0")))
    runs_per_hour: int = field(default_factory=lambda: int(os.getenv("VC_API_RUNS_PER_HOUR", "0")))
    job_workers: int = field(default_factory=lambda: int(os.getenv("VC_API_JOB_WORKERS", "2")))
    cors_origins: list[str] = field(default_factory=lambda: _list("VC_API_CORS_ORIGINS"))


settings = Settings()
