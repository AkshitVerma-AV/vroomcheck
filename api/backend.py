"""Calls into the Vroomcheck package, made safe for the API's many request threads.

Snowflake's connection may be shared between threads. A DuckDB connection may not, so on the DuckDB
backend (local development) the calls take turns. Results are converted to JSON here.
"""
from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any

from api.serialize import jsonable
from vroomcheck import config

_duckdb_lock = threading.Lock()


def guard():
    return contextlib.nullcontext() if config.BACKEND == "snowflake" else _duckdb_lock


def call(fn: Callable[..., Any], *args, **kwargs) -> Any:
    with guard():
        return jsonable(fn(*args, **kwargs))
