"""The long-lived Snowflake connection must survive an expired session: the dashboard and the
MCP server hold one connection for hours. No real Snowflake account is needed."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from snowflake.connector.errors import ProgrammingError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.db import SnowflakeConnection, _session_gone  # noqa: E402


class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn
        self.description = [("X",)]

    def execute(self, sql, params=None):
        if self._conn.expired:
            raise ProgrammingError(msg="Authentication token has expired.  The user must authenticate again.",
                                   errno=390114)
        self._conn.ran.append(sql)

    def fetchall(self):
        return [(1,)]


class _FakeRaw:
    def __init__(self, expired=False, closed=False):
        self.expired, self.closed, self.ran = expired, closed, []

    def cursor(self):
        return _FakeCursor(self)

    def is_closed(self):
        return self.closed

    def close(self):
        self.closed = True


def test_expired_token_reconnects_and_retries_once():
    stale, fresh = _FakeRaw(expired=True), _FakeRaw()
    con = SnowflakeConnection(stale, reopen=lambda: fresh)
    assert con.execute("select 1").fetchall() == [(1,)]
    assert fresh.ran == ["select 1"] and stale.closed


def test_closed_connection_is_reopened_before_running():
    closed, fresh = _FakeRaw(closed=True), _FakeRaw()
    con = SnowflakeConnection(closed, reopen=lambda: fresh)
    con.execute("select 1")
    assert fresh.ran == ["select 1"]


def test_other_errors_are_not_retried():
    class _Boom(_FakeRaw):
        def cursor(self):
            raise ProgrammingError(msg="SQL compilation error: invalid identifier 'X'", errno=904)

    opened = []
    con = SnowflakeConnection(_Boom(), reopen=lambda: opened.append(1) or _FakeRaw())
    with pytest.raises(ProgrammingError):
        con.execute("select x")
    assert opened == []


def test_session_gone_detection():
    assert _session_gone(ProgrammingError(msg="Authentication token has expired.", errno=390114))
    assert _session_gone(ProgrammingError(msg="Session no longer exists. New login required.", errno=390111))
    assert not _session_gone(ProgrammingError(msg="Object does not exist", errno=2003))
