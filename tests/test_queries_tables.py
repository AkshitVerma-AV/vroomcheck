"""The brief tables are created only when missing: the hosted dashboard's read-only role may not run
CREATE TABLE at all, even `create table if not exists` on a table that is already there."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.services import queries as q  # noqa: E402

ENSURE = (q._ensure_briefs, q._ensure_brief_runs, q._ensure_brief_reviews)


class _Con:
    """Answers the information_schema check from `tables`; refuses CREATE like the read-only role if asked."""

    def __init__(self, tables=(), refuse_create=False):
        self.tables, self.refuse_create, self.ran = set(tables), refuse_create, []

    def execute(self, sql, params=None):
        sql = " ".join(sql.split()).lower()
        self.ran.append(sql)
        if sql.startswith("create"):
            if self.refuse_create:
                raise PermissionError("Insufficient privileges: CREATE TABLE on schema ML")
            self.tables.add(sql.split(" ml.")[1].split()[0])
            return self
        self._n = int(params[1].lower() in self.tables)
        return self

    def fetchone(self):
        return (self._n,)


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(q, "_TABLES_PRESENT", set())


def test_missing_tables_are_created():
    con = _Con()
    for ensure in ENSURE:
        ensure(con)
    assert con.tables == {"briefs", "brief_runs", "brief_reviews"}


def test_existing_tables_need_no_create_right():
    con = _Con({"briefs", "brief_runs", "brief_reviews"}, refuse_create=True)
    for ensure in ENSURE:
        ensure(con)                                        # must not raise
    assert not any(s.startswith("create") for s in con.ran)


def test_the_check_runs_once_per_process():
    con = _Con()
    q._ensure_briefs(con)
    seen = len(con.ran)
    q._ensure_briefs(con)
    assert len(con.ran) == seen
