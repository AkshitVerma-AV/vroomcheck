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


# ---------------------------------------------------------------- login from a key file or from key text
@pytest.fixture(scope="module")
def pem_key():
    """A throwaway RSA key as .p8 text, made here so no real key is needed."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    der = key.private_bytes(serialization.Encoding.DER, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    return pem, der


@pytest.fixture
def login(monkeypatch):
    from vroomcheck import config

    def set_(path="", key="", password=""):
        monkeypatch.setattr(config, "SNOWFLAKE_PRIVATE_KEY_PATH", path)
        monkeypatch.setattr(config, "SNOWFLAKE_PRIVATE_KEY", key)
        monkeypatch.setattr(config, "SNOWFLAKE_PASSWORD", password)
        from vroomcheck.db import _snowflake_auth
        return _snowflake_auth()
    return set_


def test_key_file_is_used_first(login, pem_key):
    assert login(path="C:/keys/rsa_key.p8", key=pem_key[0], password="pw") == {"private_key_file": "C:/keys/rsa_key.p8"}


def test_key_text_is_used_without_a_key_file(login, pem_key):
    pem, der = pem_key
    assert login(key=pem, password="pw") == {"private_key": der}


def test_key_text_pasted_on_one_line_or_with_spaces(login, pem_key):
    pem, der = pem_key
    assert login(key=pem.replace("\n", "\n"))["private_key"] == der
    assert login(key=f"  \n{pem}\n  ")["private_key"] == der


def test_password_when_there_is_no_key(login):
    assert login(password="pw") == {"password": "pw"}


def test_a_broken_key_fails_loudly(login):
    with pytest.raises(ValueError):
        login(key="-----BEGIN PRIVATE KEY-----\nnot a key\n-----END PRIVATE KEY-----")


@pytest.mark.parametrize("main_role, creates_schema", [("TRANSFORMER", True), ("VROOMCHECK_READER", False)])
def test_only_the_pipeline_role_creates_the_ml_schema(monkeypatch, login, main_role, creates_schema):
    """The hosted dashboard logs in with the read-only role as its main role: it must not try to create
    the ML schema (it has no right to) and must be held to that one role."""
    import snowflake.connector

    from vroomcheck import config, db

    login(password="pw")
    monkeypatch.setattr(config, "SNOWFLAKE_ROLE", main_role)
    monkeypatch.setattr(config, "SNOWFLAKE_AGENT_ROLE", "VROOMCHECK_READER")
    raw = _FakeRaw()
    monkeypatch.setattr(snowflake.connector, "connect", lambda **kw: raw)
    db._open_snowflake()
    assert ("create schema if not exists ML" in raw.ran) is creates_schema
    assert ("use secondary roles none" in raw.ran) is not creates_schema
    assert raw.ran[-1] == "use schema ML"
