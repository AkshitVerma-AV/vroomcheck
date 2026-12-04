"""Agent run log: one row per agent step in ML.AGENT_RUNS.

Every agent (and, from the tool library on, every tool call) records what it did, how long it took,
how many LLM tokens it used and whether it succeeded. The Agent Console page replays a run from these
rows, and the evaluation reads cost and speed from them.

Logging must never break an agent: if the insert fails (no warehouse, missing grant) the step is
logged to the Python logger instead and the agent carries on.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from vroomcheck import config

log = logging.getLogger(__name__)

_INSERT = """insert into ML.AGENT_RUNS
    (run_id, agent, step, tool, input, output_summary, tokens_in, tokens_out, seconds, status, error)
    select ?, ?, ?, ?, parse_json(?), ?, ?, ?, ?, ?, ?"""

_step_counter: dict[str, int] = {}

# The run an agent is currently working on; tools read it so their calls land in the same run.
CURRENT_RUN: ContextVar[str | None] = ContextVar("CURRENT_RUN", default=None)


def new_run_id(prefix: str = "run") -> str:
    """Sortable, unique id for one investigation or brief, e.g. brief-20261201T153012-1a2b3c."""
    return f"{prefix}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"


def _connection():
    from vroomcheck.db import agent_connection

    return agent_connection()


def log_step(run_id: str, agent: str, *, tool: str | None = None, input: Any = None,
             output_summary: str = "", tokens_in: int = 0, tokens_out: int = 0, seconds: float = 0.0,
             status: str = "ok", error: str | None = None) -> int:
    """Append one step to ML.AGENT_RUNS and return its step number within the run."""
    step = _step_counter.get(run_id, 0) + 1
    _step_counter[run_id] = step
    params = [run_id, agent, step, tool, json.dumps(input if input is not None else {}, default=str),
              (output_summary or "")[:2000], int(tokens_in or 0), int(tokens_out or 0),
              round(float(seconds or 0.0), 3), status, (error or None) and str(error)[:2000]]
    log.info("agent step %s #%s %s/%s %s %.1fs", run_id, step, agent, tool, status, seconds or 0)
    if config.BACKEND != "snowflake":
        return step
    try:
        _connection().execute(_INSERT, params)
    except Exception as e:                    # never let logging stop an agent
        log.warning("could not write agent step to ML.AGENT_RUNS: %s", e)
    return step


@contextmanager
def step(run_id: str, agent: str, tool: str | None = None, input: Any = None):
    """Time a block and log it as one step. Set rec["output_summary"], rec["status"], rec["tokens_in"],
    rec["tokens_out"] inside the block; an exception is logged with status "error" and re-raised."""
    rec: dict[str, Any] = {"output_summary": "", "status": "ok", "tokens_in": 0, "tokens_out": 0}
    t0 = time.perf_counter()
    try:
        yield rec
    except Exception as e:
        log_step(run_id, agent, tool=tool, input=input, output_summary=rec["output_summary"],
                 tokens_in=rec["tokens_in"], tokens_out=rec["tokens_out"],
                 seconds=time.perf_counter() - t0, status="error", error=repr(e))
        raise
    log_step(run_id, agent, tool=tool, input=input, output_summary=rec["output_summary"],
             tokens_in=rec["tokens_in"], tokens_out=rec["tokens_out"],
             seconds=time.perf_counter() - t0, status=rec["status"])
