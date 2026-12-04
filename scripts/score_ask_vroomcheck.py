"""Score Ask Vroomcheck on the test set (tests/ask_vroomcheck_questions.csv).

For each question the agent writes and runs its own SQL; its rows are compared with the rows of the
question's expected_sql (run on the same read-only role):

  exact         format_answer(agent rows) == expected_answer (same values, order and column names)
  same values   same values in the same order, under different column names (a month may be 2024-01-01)
  any order     same rows in a different order (only for questions without "top"/"most"/"per"/"monthly")
  split columns the same values with text split over more columns (make | model instead of "make model")
  rounding      the same, except that the agent kept decimals the expected SQL rounded away
  extra columns every expected column is there, plus extra ones (e.g. a count next to each vehicle)
  wrong         anything else

    python scripts/score_ask_vroomcheck.py              # first 10 questions
    python scripts/score_ask_vroomcheck.py --all        # all 25
    python scripts/score_ask_vroomcheck.py --only 7 21  # chosen question numbers
    python scripts/score_ask_vroomcheck.py --all --out results.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from check_ask_vroomcheck import _fmt, format_answer

from vroomcheck.agents.ask import _connection, ask

CSV_PATH = ROOT / "tests" / "ask_vroomcheck_questions.csv"
ORDERED = re.compile(r"\b(top|most|monthly|per (month|year|quarter)|which month)\b", re.IGNORECASE)


MONTH_START = re.compile(r"^(\d{4}-\d{2})-01$")


def _cell(v) -> str:
    """A value as format_answer writes it, with a month start (2024-01-01) written as the month (2024-01)."""
    return MONTH_START.sub(r"\1", _fmt(v))


def _norm(rows) -> list[tuple[str, ...]]:
    return [tuple(_cell(v) for v in r) for r in rows]


def _same(expected: tuple, got: tuple) -> bool:
    """Same values, allowing the agent more decimals than an expected value rounded in its SQL (8.968 vs 9)."""
    if len(expected) != len(got):
        return False
    for e, g in zip(expected, got):
        if e == g:
            continue
        try:
            places = len(e.split(".")[1]) if "." in e else 0
            if round(float(g), places) != float(e):
                return False
        except ValueError:
            return False
    return True


def _extra_columns(expected: list[tuple], got: list[tuple]) -> bool:
    """Every expected row appears inside the matching agent row (agent may add columns)."""
    if len(expected) != len(got) or not expected or len(got[0]) <= len(expected[0]):
        return False
    return all(set(e) <= set(g) for e, g in zip(expected, got)) or \
        Counter(tuple(sorted(e)) for e in expected) == Counter(
            tuple(sorted(v for v in g if v in set(sum(expected, ())))) for g in got)


def _joined(rows: list[tuple]) -> list[str]:
    return [" ".join(" ".join(r).split()) for r in rows]


def grade(question: str, expected_answer: str, expected_rows: list[tuple], result: dict) -> str:
    if result.get("status") != "answered":
        return "wrong"
    got = _norm(result["rows"])
    if format_answer(result["columns"], [tuple(r) for r in result["rows"]]) == expected_answer:
        return "exact"
    if got == expected_rows:
        return "same values"
    if len(got) == len(expected_rows) and all(_same(e, g) for e, g in zip(expected_rows, got)):
        return "rounding"
    if not ORDERED.search(question) and Counter(got) == Counter(expected_rows):
        return "any order"
    if _joined(got) == _joined(expected_rows):
        return "split columns"
    if _extra_columns(expected_rows, got):
        return "extra columns"
    return "wrong"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="score all questions (default: the first 10)")
    ap.add_argument("--only", type=int, nargs="*", help="question numbers to score, e.g. --only 7 21")
    ap.add_argument("--out", help="write the per-question results to this JSON file")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        questions = list(enumerate(csv.DictReader(f), 1))
    if args.only:
        questions = [q for q in questions if q[0] in set(args.only)]
    elif not args.all:
        questions = questions[:10]

    con = _connection()
    results, right = [], 0
    for n, q in questions:
        t0 = time.perf_counter()
        expected_rows = _norm(con.execute(q["expected_sql"]).fetchall())
        res = ask(q["question"])
        verdict = grade(q["question"], q["expected_answer"], expected_rows, res)
        ok = verdict != "wrong"
        right += ok
        got = format_answer(res["columns"], [tuple(r) for r in res["rows"]]) if res["rows"] else "(no rows)"
        print(f"Q{n:02d} {'RIGHT' if ok else 'WRONG'} ({verdict}, {res['attempts']} attempt(s), "
              f"{time.perf_counter() - t0:.0f}s) {q['question']}")
        if not ok:
            print(f"     expected: {q['expected_answer'][:300]}\n     agent:    {got[:300]}\n"
                  f"     status:   {res['status']}  sql: {(res['sql'] or '-')[:400]}")
        print(f"     answer:   {res['answer'][:300]}")
        results.append({"n": n, "question": q["question"], "verdict": verdict, "right": ok,
                        "expected_answer": q["expected_answer"], "agent_answer": got, "answer": res["answer"],
                        "sql": res["sql"], "attempts": res["attempts"], "status": res["status"],
                        "run_id": res["run_id"]})
    print(f"\nScore: {right}/{len(questions)} right")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
