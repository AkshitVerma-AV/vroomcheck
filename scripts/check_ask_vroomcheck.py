"""Re-run the Ask Vroomcheck test set against Snowflake and compare the answers.

Each expected_sql in tests/ask_vroomcheck_questions.csv runs with the agent's read-only role
(VROOMCHECK_READER), and its result is formatted the same way as expected_answer. The answers
depend on the data, so after a pipeline rebuild run with --update to refresh them.

    python scripts/check_ask_vroomcheck.py            # report questions whose answer changed
    python scripts/check_ask_vroomcheck.py --update   # rewrite expected_answer from the current data
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import decimal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vroomcheck import config  # noqa: E402
from vroomcheck.db import connect_snowflake  # noqa: E402

CSV_PATH = ROOT / "tests" / "ask_vroomcheck_questions.csv"
FIELDS = ["question", "expected_sql", "expected_answer"]


def _fmt(v) -> str:
    if isinstance(v, (dt.date, dt.datetime)):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (float, decimal.Decimal)):
        f = float(v)
        return str(int(f)) if f.is_integer() else f"{f:.3f}".rstrip("0").rstrip(".")
    return "" if v is None else str(v)


def format_answer(cols: list[str], rows: list[tuple]) -> str:
    """One value -> the value; one row -> col=value pairs; one column -> a; b; two columns -> a: b; else a | b."""
    if not rows:
        return "(none)"
    if len(rows) == 1 and len(cols) == 1:
        return _fmt(rows[0][0])
    if len(rows) == 1:
        return ", ".join(f"{c}={_fmt(v)}" for c, v in zip(cols, rows[0]))
    if len(cols) == 1:
        return "; ".join(_fmt(r[0]) for r in rows)
    if len(cols) == 2:
        return "; ".join(f"{_fmt(a)}: {_fmt(b)}" for a, b in rows)
    return "; ".join(" | ".join(_fmt(v) for v in r) for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="rewrite expected_answer from the current data")
    args = ap.parse_args()

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    con = connect_snowflake(role=config.SNOWFLAKE_AGENT_ROLE)
    changed = 0
    for i, r in enumerate(rows, 1):
        res = con.execute(r["expected_sql"])
        got = format_answer([d[0].lower() for d in res.description], res.fetchall())
        if got != r["expected_answer"]:
            changed += 1
            print(f"Q{i:02d} changed: {r['question']}\n     was: {r['expected_answer']}\n     now: {got}")
            r["expected_answer"] = got
    con.close()

    if args.update and changed:
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, quoting=csv.QUOTE_ALL)
            w.writeheader()
            w.writerows(rows)
        print(f"updated {changed} answer(s) in {CSV_PATH.name}")
    else:
        print(f"{len(rows) - changed} of {len(rows)} answers match the current data")
    return 1 if changed and not args.update else 0


if __name__ == "__main__":
    raise SystemExit(main())
