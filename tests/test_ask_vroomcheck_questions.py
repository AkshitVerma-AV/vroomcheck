"""Shape checks for the Ask Vroomcheck test set (tests/ask_vroomcheck_questions.csv).

They run without Snowflake: every expected_sql must be a single read-only SELECT that only reads
MARTS and ML tables, the schemas the agent's read-only role can see. Checking the answers against
the warehouse is scripts/check_ask_vroomcheck.py, which needs a Snowflake login."""
from __future__ import annotations

import csv
import re
from pathlib import Path

CSV_PATH = Path(__file__).resolve().parent / "ask_vroomcheck_questions.csv"
WRITE_WORDS = r"\b(insert|update|delete|merge|create|drop|alter|truncate|grant|revoke|copy|put|call)\b"


def _rows() -> list[dict]:
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_has_25_complete_questions():
    rows = _rows()
    assert len(rows) == 25
    assert list(rows[0]) == ["question", "expected_sql", "expected_answer"]
    assert all(v.strip() for r in rows for v in r.values())
    assert len({r["question"] for r in rows}) == 25


def test_sql_is_a_single_read_only_select():
    for r in _rows():
        sql = r["expected_sql"].strip().lower()
        assert sql.startswith(("select", "with")), r["question"]
        assert ";" not in sql.rstrip(";"), r["question"]
        assert not re.search(WRITE_WORDS, sql), r["question"]


def test_sql_reads_only_marts_and_ml():
    for r in _rows():
        sql = r["expected_sql"].lower()
        schemas = set(re.findall(r"\bvroomcheck\.(\w+)\.", sql))
        assert schemas and schemas <= {"marts", "ml"}, (r["question"], schemas)
        assert not re.search(r"(?<![\w.])(raw|staging|ref)\.\w+", sql), r["question"]
