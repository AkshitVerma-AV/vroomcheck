"""Warehouse connection helper.

The ML layer, the agents, the MCP server and the dashboard run on Snowflake
(database VROOMCHECK, ML results in schema ML) when config.BACKEND is
"snowflake", the default. connect() then returns a small wrapper with the same
calls the code uses on DuckDB: execute(sql, params) returning fetchone /
fetchall / df, plus write_df to save a DataFrame as a table. SQL in the ML
modules is written in Snowflake's dialect.

connect_duckdb() opens the local DuckDB file, which is still the dbt dev target
and the source for the one-time move of the ML layer to Snowflake.
"""
from __future__ import annotations

from functools import lru_cache

import duckdb
import pandas as pd

from vroomcheck import config
from vroomcheck.config import WAREHOUSE_PATH


def connect_duckdb(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    WAREHOUSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WAREHOUSE_PATH), read_only=read_only)
    if not read_only:
        for schema in ("raw", "ml"):
            con.execute(f"create schema if not exists {schema}")
    return con


class _Result:
    def __init__(self, cur):
        self._cur = cur
        self.description = cur.description

    def fetchone(self):
        return self._cur.fetchone()

    def fetchall(self):
        return self._cur.fetchall()

    def df(self) -> pd.DataFrame:
        try:
            df = self._cur.fetch_pandas_all()
        except Exception:      # result types Arrow cannot carry (e.g. VECTOR): build the frame row by row
            cols = [d[0] for d in self._cur.description]
            df = pd.DataFrame(self._cur.fetchall(), columns=cols)
        df.columns = [c.lower() for c in df.columns]
        return df


# Snowflake error numbers meaning the session or its token is gone, so a fresh login fixes it:
# 390111 session no longer exists, 390112 session expired, 390114 authentication token expired,
# 250001 could not connect, 250002 connection is closed.
_SESSION_GONE_ERRNOS = {390111, 390112, 390114, 250001, 250002}


def _session_gone(err: Exception) -> bool:
    if getattr(err, "errno", None) in _SESSION_GONE_ERRNOS:
        return True
    msg = str(err).lower()
    return "token has expired" in msg or "session no longer exists" in msg or "connection is closed" in msg


class SnowflakeConnection:
    """A DuckDB-style face on a Snowflake connection (qmark parameters, lower-case result columns).

    Long-lived processes (the dashboard, the MCP server) hold one of these for hours. The session is
    kept alive with a heartbeat, and if it still expires (for example after the laptop sleeps), the
    next statement logs in again and is retried once, instead of failing with "token has expired".
    """

    def __init__(self, raw, reopen=None):
        self._raw = raw
        self._reopen = reopen          # callable returning a fresh raw connection, or None

    def _reconnect(self) -> None:
        try:
            self._raw.close()
        except Exception:
            pass
        self._raw = self._reopen()

    def _ensure_open(self) -> None:
        if self._reopen is not None and self._raw.is_closed():
            self._reconnect()

    def execute(self, sql: str, params=None) -> _Result:
        self._ensure_open()
        try:
            cur = self._raw.cursor()
            cur.execute(sql, params)
        except Exception as e:
            if self._reopen is None or not _session_gone(e):
                raise
            # the statement never ran (the login was rejected), so running it again is safe
            self._reconnect()
            cur = self._raw.cursor()
            cur.execute(sql, params)
        return _Result(cur)

    def write_df(self, df: pd.DataFrame, table: str, transient: bool = True) -> None:
        """Replace schema.table with the contents of df (columns become upper-case identifiers)."""
        from snowflake.connector.pandas_tools import write_pandas

        self._ensure_open()
        schema, name = table.upper().split(".")
        write_pandas(self._raw, df, name, schema=schema, auto_create_table=True, overwrite=True,
                     quote_identifiers=False, use_logical_type=True,
                     table_type="transient" if transient else "")

    def close(self) -> None:
        self._raw.close()


def _private_key_der(pem: str) -> bytes:
    """The private key text from SNOWFLAKE_PRIVATE_KEY as DER bytes, the form the connector takes.

    Accepts the .p8 file as pasted into a secrets box: real line breaks, or literal \\n when the key was
    squeezed onto one line, and stray spaces around it. Encrypted keys are not supported."""
    from cryptography.hazmat.primitives import serialization

    text = pem.strip().replace("\\n", "\n")
    key = serialization.load_pem_private_key(text.encode(), password=None)
    return key.private_bytes(encoding=serialization.Encoding.DER, format=serialization.PrivateFormat.PKCS8,
                             encryption_algorithm=serialization.NoEncryption())


def _snowflake_auth() -> dict:
    """Login arguments: the key file, else the key text (hosted dashboard), else the password."""
    if config.SNOWFLAKE_PRIVATE_KEY_PATH:
        return {"private_key_file": config.SNOWFLAKE_PRIVATE_KEY_PATH}
    if config.SNOWFLAKE_PRIVATE_KEY:
        return {"private_key": _private_key_der(config.SNOWFLAKE_PRIVATE_KEY)}
    return {"password": config.SNOWFLAKE_PASSWORD}


def _open_snowflake(role: str | None = None):
    import snowflake.connector

    role = role or config.SNOWFLAKE_ROLE
    auth = _snowflake_auth()
    raw = snowflake.connector.connect(
        account=config.SNOWFLAKE_ACCOUNT, user=config.SNOWFLAKE_USER, role=role,
        warehouse=config.SNOWFLAKE_WAREHOUSE, database=config.SNOWFLAKE_DATABASE,
        paramstyle="qmark", application="vroomcheck",
        client_session_keep_alive=True,        # heartbeat so an idle dashboard keeps its session
        **auth)
    cur = raw.cursor()
    # The main role creates the ML schema on a new account. It checks first: a role that may write tables
    # but not create schemas (the hosted dashboard's VROOMCHECK_APP_WRITER) fails on `create schema if not
    # exists` even when the schema is there. The read-only agent role never tries, and is held to itself.
    if role.upper() == config.SNOWFLAKE_ROLE.upper() != config.SNOWFLAKE_AGENT_ROLE.upper():
        if not cur.execute("show schemas like 'ML' in database").fetchall():
            cur.execute("create schema ML")
    else:
        # Snowflake activates all of a user's granted roles as secondary roles by default, which would
        # hand the agents the pipeline role's write access. Restrict the session to the requested role.
        cur.execute("use secondary roles none")
    cur.execute("use schema ML")
    return raw


def connect_snowflake(role: str | None = None) -> SnowflakeConnection:
    return SnowflakeConnection(_open_snowflake(role), reopen=lambda: _open_snowflake(role))


def connect(read_only: bool = False):
    if config.BACKEND == "snowflake":
        return connect_snowflake()
    return connect_duckdb(read_only)


@lru_cache(maxsize=1)
def shared_connection():
    """One long-lived connection for the read path (dashboard, MCP server, agents)."""
    return connect(read_only=True)


@lru_cache(maxsize=1)
def agent_connection():
    """Connection for the AI agents' tools: on Snowflake it uses the read-only agent role, so an agent
    can query MARTS and ML but cannot change or drop anything (on DuckDB, a read-only file handle)."""
    if config.BACKEND == "snowflake":
        return connect_snowflake(role=config.SNOWFLAKE_AGENT_ROLE)
    return connect_duckdb(read_only=True)


def table_exists(con, schema: str, name: str) -> bool:
    if isinstance(con, SnowflakeConnection):
        schema, name = schema.upper(), name.upper()
    return con.execute("select count(*) from information_schema.tables where table_schema = ? and table_name = ?",
                       [schema, name]).fetchone()[0] > 0
