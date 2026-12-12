"""Ask Vroomcheck: answer a plain-English question about the warehouse with one read-only SQL query.

    question ─► ask_sql (LLM writes one SELECT) ─► guardrails ─► ask_run (read-only role) ─► ask_answer
                    ▲                                    │ rejected or Snowflake error
                    └───────── retry with the error (at most 2) ─────────┘

Guardrails, checked on every query before it runs:
  * read-only    exactly one SELECT / WITH statement, parsed with sqlglot (not just a regex), no write words
  * allowed data only MARTS and ML tables (no RAW, STAGING, REF or system views), no system functions
  * row limit    always at most MAX_ROWS, even when the LLM writes a bigger LIMIT
The query then runs on the agent's read-only Snowflake role (db.agent_connection), so even a query
the checks missed could not change anything. If the tables cannot answer the question, the LLM
says so instead of writing SQL, and an empty result is reported as "no matching data", never guessed.

Every step is logged to ML.AGENT_RUNS (run_id "ask-..."), like the other agents.
"""
from __future__ import annotations

import datetime as dt
import decimal
import json
import logging
import math
import re
import time
from functools import lru_cache
from typing import Any

import sqlglot
from sqlglot import exp

from vroomcheck.agents import llm, runlog

log = logging.getLogger(__name__)

AGENT = "ask"
MAX_ROWS = 200
MAX_RETRIES = 2                      # extra attempts after the first, each one sent the previous error
ANSWER_ROWS = 50                     # rows shown to the answer-writing LLM
ALLOWED_SCHEMAS = {"MARTS", "ML"}
DATABASE = "VROOMCHECK"
WRITE_WORDS = r"\b(insert|update|delete|merge|create|drop|alter|truncate|grant|revoke|copy|put|call)\b"
BLOCKED_FUNCTIONS = ("system$", "result_scan", "get_ddl", "query_history", "login_history")
READ_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)


NO_KEY_MESSAGE = ("Ask Vroomcheck needs an LLM key (GROQ_API_KEY, OPENAI_API_KEY or GEMINI_API_KEY in .env) "
                  "to write the query.")
REFUSED_MESSAGE = "Refused: Ask Vroomcheck only reads data; it never changes, deletes or adds anything."


class GuardrailError(ValueError):
    """The SQL was refused before it reached the warehouse."""


# ---------------------------------------------------------------- schema
def _connection():
    from vroomcheck.db import agent_connection

    return agent_connection()


_TYPE_SHORT = [("TIMESTAMP", "ts"), ("NUMBER", "num"), ("FLOAT", "float"), ("TEXT", "text"),
               ("VARCHAR", "text"), ("BOOLEAN", "bool"), ("DATE", "date"), ("VARIANT", "json"),
               ("VECTOR", "vector")]


def _short_type(t: str) -> str:
    t = (t or "").upper()
    return next((s for k, s in _TYPE_SHORT if t.startswith(k)), t.lower())


@lru_cache(maxsize=1)
def schema_description() -> str:
    """One line per allowed table: SCHEMA.TABLE(column type, ...), read once from information_schema."""
    rows = _connection().execute(
        "select table_schema, table_name, column_name, data_type from vroomcheck.information_schema.columns "
        "where table_schema in ('MARTS', 'ML') order by table_schema, table_name, ordinal_position").fetchall()
    tables: dict[str, list[str]] = {}
    for schema, table, col, typ in rows:
        tables.setdefault(f"{schema}.{table}", []).append(f"{col.lower()} {_short_type(typ)}")
    return "\n".join(f"{t.lower()}({', '.join(cols)})" for t, cols in tables.items())


SQL_SYSTEM = """You write one Snowflake SQL query that answers a question about NHTSA vehicle-safety data.
Return JSON: {"sql": "<one SELECT statement>", "explanation": "<one sentence>"}.
If the tables below cannot answer the question, return {"sql": null, "explanation": "<why not>"}; never guess.
If the question asks to change, delete or add data, return {"sql": null, "refused": true, "explanation": "<one sentence>"}.

Rules:
- One SELECT (or WITH ... SELECT) statement only; never write, create or change anything.
- Use only these tables, always fully qualified as vroomcheck.marts.<table> or vroomcheck.ml.<table>.
- Vehicle, component and status values are upper case. Match vehicles on exact names: make = 'HONDA' and model = 'CR-V'
  (that excludes 'CR-V HYBRID'). Booleans are columns like is_fire / is_crash.
- marts.fct_complaints has one row per complaint; received_date / received_month say when it arrived.
  Complaints by component: group fct_complaints by primary_component, so each complaint counts once.
  marts.bridge_complaint_component lists every component a complaint names; use it only when the
  question asks about all components mentioned, or to filter on one component.
- Periods (write them the way people read them):
  per month:   to_char(received_month, 'YYYY-MM') as month ... group by received_month (no join needed)
  per year:    year(received_date) as year ... group by 1
  per quarter: 'Q' || d.quarter as quarter from fct_complaints c join marts.dim_date d
               on d.date_day = c.received_date ... group by d.quarter (to_char has no quarter format)
  marts.dim_date has one row per day, so never join it on a month column.
- ml.backtest_results has one row per past recall and detector; use detector = 'poisson' (lower case,
  the live detector) unless the question names another.
- For "which ..." questions return each item once (DISTINCT), sorted.
- "From 2020 to 2025" or "in 2025" about complaints means when they were received, not the model year.
- An investigation with no closed_date is still open:
  coalesce(to_char(closed_date, 'YYYY-MM-DD'), 'still open') as closed_date.
- A "vehicle model" is make and model together; return them as one column, e.g. make || ' ' || model.
- Recalls covering a vehicle: marts.bridge_recall_vehicle joined to marts.fct_recalls on campno.
  Investigations covering a vehicle: marts.bridge_investigation_vehicle joined to marts.fct_investigations.
- ml.alerts has one row per defect cluster; status is EMERGING, RECALLED, WATCH or NON-DEFECT.
  Name each alert by its cluster_id (one vehicle model can have several alerts).
- ml.cluster_members links each complaint (odino) to its defect cluster (cluster_id).
- ml.cluster_model_years is the binomial model-year test: one row per cluster and model year,
  is_elevated = true for the affected model years.
- Give columns short, clear aliases. For "top N" questions order by the measure descending and LIMIT N.
- Return each item with the value that qualifies it (a recall with its date, an alert with the count
  the question filters on), as long as each item still appears once; for "how many of the X ..." also
  give the total X. No unrelated columns.

Tables (column type):
{schema}"""

ANSWER_SYSTEM = """You turn the result of a SQL query into a short plain-English answer (1-3 sentences).
Use ONLY the values in the result rows. Do not add, estimate or round numbers that are not there.
If the result is empty, say the data has no match for the question.
Return JSON: {"answer": "<text>"}."""


# ---------------------------------------------------------------- guardrails
def _strip_strings(sql: str) -> str:
    """The SQL with string literals and comments blanked, so the write-word check sees only code."""
    sql = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def _limit_value(node: exp.Expression) -> int | None:
    lim = node.args.get("limit")
    if lim is None:
        return None
    val = lim.args.get("expression")
    try:
        return int(val.this) if isinstance(val, exp.Literal) else None
    except (TypeError, ValueError):
        return None


def validate_sql(sql: str) -> str:
    """Check the guardrails and return the SQL to run, with the row limit enforced.

    Raises GuardrailError with a message the LLM can act on."""
    if not sql or not sql.strip():
        raise GuardrailError("empty query")
    text = sql.strip().rstrip(";").strip()
    if re.search(WRITE_WORDS, _strip_strings(text), re.IGNORECASE):
        raise GuardrailError("only read-only SELECT queries are allowed (found a write keyword)")
    try:
        statements = [s for s in sqlglot.parse(text, read="snowflake") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise GuardrailError(f"the query could not be parsed: {str(e).splitlines()[0]}") from e
    if len(statements) != 1:
        raise GuardrailError(f"exactly one statement is allowed, found {len(statements)}")
    root = statements[0]
    if not isinstance(root, READ_ROOTS):
        raise GuardrailError(f"only SELECT or WITH ... SELECT is allowed, not {type(root).__name__.upper()}")
    for node in root.walk():
        if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop,
                             exp.Alter, exp.Command, exp.TruncateTable)):
            raise GuardrailError(f"{type(node).__name__.upper()} is not allowed inside a query")

    ctes = {c.alias_or_name.lower() for c in root.find_all(exp.CTE)}
    for t in root.find_all(exp.Table):
        name, schema, catalog = t.name, (t.db or "").upper(), (t.catalog or "").upper()
        if not schema:
            if name.lower() in ctes:
                continue
            raise GuardrailError(f"table '{name}' must be written as vroomcheck.marts.{name} or vroomcheck.ml.{name}")
        if schema not in ALLOWED_SCHEMAS:
            raise GuardrailError(f"table {schema}.{name.upper()} is outside the allowed schemas (MARTS, ML)")
        if catalog and catalog != DATABASE:
            raise GuardrailError(f"database {catalog} is not allowed; use {DATABASE}")
    for f in root.find_all(exp.Func):
        fname = (f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower()
        if fname.startswith(BLOCKED_FUNCTIONS):
            raise GuardrailError(f"function {fname} is not allowed")

    limit = _limit_value(root) if isinstance(root, exp.Select) else None
    if isinstance(root, exp.Select) and not root.args.get("fetch"):
        if limit is None or limit > MAX_ROWS:
            root = root.limit(MAX_ROWS)           # replaces a missing or larger LIMIT
        return root.sql(dialect="snowflake")
    # set operations and FETCH clauses: cap the whole result from outside
    return f"select * from ({root.sql(dialect='snowflake')}) limit {MAX_ROWS}"


# ---------------------------------------------------------------- answer
def _jsonable(v: Any) -> Any:
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat()[:10] if not isinstance(v, dt.datetime) else v.isoformat()
    if isinstance(v, decimal.Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text or "")}


def _allowed_numbers(question: str, rows: list[list]) -> set[str]:
    """Every number the answer may mention: the values in the rows (as written and rounded) and in the question."""
    ok = set(_numbers(question))
    for r in rows:
        for v in r:
            ok |= _numbers(str(v))
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                f = float(v)
                ok |= {str(round(f)), f"{f:.1f}", f"{f:.2f}", f"{f:.0f}"}
                if abs(f) < 1:
                    ok |= {f"{f * 100:.0f}", f"{f * 100:.1f}"}  # a share written as a percentage
    return ok


def _plain_answer(columns: list[str], rows: list[list]) -> str:
    """Deterministic answer straight from the rows, used without an LLM or when its answer is refused."""
    if not rows:
        return "The data has no match for this question (the query returned no rows)."
    if len(rows) == 1 and len(columns) == 1:
        return f"{columns[0]}: {rows[0][0]}"
    shown = "; ".join(", ".join(f"{c}={v}" for c, v in zip(columns, r)) for r in rows[:10])
    more = f" (and {len(rows) - 10} more rows)" if len(rows) > 10 else ""
    return f"{len(rows)} row(s): {shown}{more}"


def write_answer(question: str, columns: list[str], rows: list[list]) -> tuple[str, str]:
    """(answer, how): an LLM sentence that uses only the returned values, or a plain fallback."""
    if not rows:
        return _plain_answer(columns, rows), "empty"
    if llm.active_provider() == "offline":
        return _plain_answer(columns, rows), "plain"
    payload = {"question": question, "columns": columns, "rows": rows[:ANSWER_ROWS],
               "rows_total": len(rows)}
    try:
        text = str(llm.chat_json(ANSWER_SYSTEM, json.dumps(payload, default=str), role="draft").get("answer", ""))
    except Exception as e:                    # the query already answered; the sentence is optional
        log.warning("answer step failed (%s); using the plain answer", e)
        return _plain_answer(columns, rows), "plain"
    # gpt-oss sometimes writes 4 381 878 with narrow no-break spaces: make those commas, other odd spaces plain
    text = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", ",", text)
    text = re.sub(r"[   ‑]", lambda m: "-" if m.group() == "‑" else " ", text)
    unknown = _numbers(text) - _allowed_numbers(question, rows)
    if not text.strip() or unknown:
        log.warning("answer used numbers not in the result %s; using the plain answer", sorted(unknown))
        return _plain_answer(columns, rows), "plain (llm answer refused)"
    return text.strip(), "llm"


# ---------------------------------------------------------------- the agent
def _log(run_id: str, step: str, t0: float, *, tool: str | None, input: dict, summary: str,
         status: str = "ok", error: str | None = None) -> None:
    tin, tout = llm.take_usage()
    runlog.log_step(run_id, step, tool=tool, input=input, output_summary=summary, tokens_in=tin,
                    tokens_out=tout, seconds=time.perf_counter() - t0, status=status, error=error)


def ask(question: str) -> dict:
    """Answer a question with one guarded, read-only query.

    Returns {"sql", "columns", "rows", "answer", "run_id"} plus "explanation", "attempts" and "status":
    "answered", "unanswerable" (the data cannot answer it), "refused" (it asks to change data) or "failed"."""
    run_id = runlog.new_run_id(AGENT)
    llm.take_usage()                          # start this run's token count from zero
    out: dict[str, Any] = {"sql": None, "columns": [], "rows": [], "answer": "", "run_id": run_id,
                           "explanation": "", "attempts": 0, "status": "failed"}
    if llm.active_provider() == "offline":
        out["answer"] = NO_KEY_MESSAGE
        runlog.log_step(run_id, "ask_sql", tool="template", input={"question": question},
                        output_summary=out["answer"], status="error", error="no LLM provider")
        return out

    system = SQL_SYSTEM.replace("{schema}", schema_description())
    feedback = ""
    for attempt in range(1, MAX_RETRIES + 2):
        out["attempts"] = attempt
        user = f"Question: {question}"
        if feedback:
            user += (f"\n\nYour previous query failed:\n{feedback}\n"
                     "Fix it and return the corrected query in the same JSON format.")
        step_input = {"question": question, "attempt": attempt, **({"previous_error": feedback} if feedback else {})}

        # ask_sql: the LLM writes the query, then the guardrails check it
        t0 = time.perf_counter()
        try:
            draft = llm.chat_json(system, user, role="draft")
        except Exception as e:
            _log(run_id, "ask_sql", t0, tool=llm.last_model(), input=step_input, summary="LLM call failed",
                 status="error", error=repr(e))
            out["answer"] = ("The AI service has reached its usage limit or is unavailable right now. "
                             "Please try again in a few minutes.")
            return out
        sql, out["explanation"] = draft.get("sql"), str(draft.get("explanation") or "")
        if not sql:                            # the model declines: a request to change data, or data we do not have
            if draft.get("refused"):
                out.update(status="refused", answer=f"{REFUSED_MESSAGE} {out['explanation']}".strip())
            else:
                out.update(status="unanswerable",
                           answer=f"The Vroomcheck data cannot answer this question. {out['explanation']}".strip())
            _log(run_id, "ask_sql", t0, tool=llm.last_model(), input=step_input,
                 summary=out["answer"], status=out["status"])
            return out
        try:
            safe_sql = validate_sql(str(sql))
        except GuardrailError as e:
            feedback = f"Rejected by the guardrails: {e}\nQuery:\n{sql}"
            _log(run_id, "ask_sql", t0, tool=llm.last_model(), input=step_input, summary=str(sql)[:2000],
                 status="retry" if attempt <= MAX_RETRIES else "rejected", error=str(e))
            continue
        _log(run_id, "ask_sql", t0, tool=llm.last_model(), input=step_input, summary=safe_sql[:2000])

        # ask_run: the read-only role runs it
        t0 = time.perf_counter()
        try:
            res = _connection().execute(safe_sql)
            columns = [d[0].lower() for d in res.description]
            rows = [[_jsonable(v) for v in r] for r in res.fetchall()[:MAX_ROWS]]
        except Exception as e:
            # Snowflake puts the useful part (e.g. "invalid identifier 'D.QUARTER_NUM'") on the second line
            msg = " ".join(line.strip() for line in str(e).splitlines() if line.strip())[:500] or repr(e)
            feedback = f"Snowflake returned an error: {msg}\nQuery:\n{safe_sql}"
            _log(run_id, "ask_run", t0, tool="snowflake", input={"sql": safe_sql}, summary=msg,
                 status="retry" if attempt <= MAX_RETRIES else "error", error=msg)
            continue
        _log(run_id, "ask_run", t0, tool="snowflake", input={"sql": safe_sql},
             summary=f"{len(rows)} row(s), columns {columns}")
        out.update(sql=safe_sql, columns=columns, rows=rows)
        break
    else:
        if "found a write keyword" in feedback or "only read-only" in feedback:
            out.update(status="refused", answer=REFUSED_MESSAGE)   # it kept writing a change: a refusal, not a bug
        else:
            out["answer"] = ("I could not write a query that passes the checks and runs, so I will not guess. "
                             f"Last problem: {feedback.splitlines()[0] if feedback else 'unknown'}")
        return out

    # ask_answer: a short sentence that uses only the returned values
    t0 = time.perf_counter()
    out["answer"], how = write_answer(question, out["columns"], out["rows"])
    out["status"] = "answered"
    _log(run_id, "ask_answer", t0, tool=llm.last_model() if how == "llm" else "rules",
         input={"rows": len(out["rows"]), "explanation": out["explanation"]}, summary=out["answer"], status="ok" if how != "plain (llm answer refused)"
         else "fallback")
    return out


# ---------------------------------------------------------------- reading past runs back (no LLM)
def _as_dict(v) -> dict:
    if isinstance(v, dict):
        return v
    try:
        return json.loads(v) if v else {}
    except (TypeError, ValueError):
        return {}


def run_from_steps(run_id: str, steps: list[dict]) -> dict:
    """Rebuild an ask() result from its logged steps (rows are not logged; re-run the SQL to see them)."""
    steps = sorted(steps, key=lambda s: int(s.get("step") or 0))
    sql_steps = [s for s in steps if s["agent"] == "ask_sql"]
    first = _as_dict(sql_steps[0]["input"]) if sql_steps else {}
    runs_ok = [s for s in steps if s["agent"] == "ask_run" and s["status"] == "ok"]
    answer_step = next((s for s in steps if s["agent"] == "ask_answer"), None)
    declined = next((s for s in sql_steps if s["status"] in ("unanswerable", "refused")), None)
    if answer_step:
        status, answer = "answered", answer_step["output_summary"]
    elif declined:
        status, answer = declined["status"], declined["output_summary"]
    else:
        last = steps[-1] if steps else {}
        refused = any("write keyword" in str(s.get("error") or "") for s in steps)
        status = "refused" if refused else "failed"
        answer = REFUSED_MESSAGE if refused else f"Failed: {last.get('error') or last.get('output_summary') or 'unknown'}"
    return {"run_id": run_id, "question": first.get("question", ""), "status": status, "answer": answer or "",
            "sql": _as_dict(runs_ok[-1]["input"]).get("sql") if runs_ok else None,
            "explanation": _as_dict(answer_step["input"]).get("explanation", "") if answer_step else "",
            "attempts": len(sql_steps), "asked_at": steps[0].get("created_at") if steps else None,
            "tokens": sum(int(s.get("tokens_in") or 0) + int(s.get("tokens_out") or 0) for s in steps),
            "columns": [], "rows": []}


def recent_runs(limit: int = 10) -> list[dict]:
    """The last `limit` Ask Vroomcheck runs from ML.AGENT_RUNS, newest first, read back without the LLM."""
    cur = _connection().execute(f"""
        with r as (select run_id, min(created_at) as t from vroomcheck.ml.agent_runs
                   where run_id like 'ask-%' group by run_id order by t desc limit {int(limit)})
        select a.run_id, a.step, a.agent, a.input, a.output_summary, a.tokens_in, a.tokens_out, a.status,
               a.error, a.created_at
        from vroomcheck.ml.agent_runs a join r on r.run_id = a.run_id order by r.t desc, a.step""")
    cols = [d[0].lower() for d in cur.description]
    by_run: dict[str, list[dict]] = {}
    for row in cur.fetchall():
        rec = dict(zip(cols, row))
        by_run.setdefault(rec["run_id"], []).append(rec)
    return [run_from_steps(rid, steps) for rid, steps in by_run.items()]


def rerun_sql(sql: str) -> tuple[list[str], list[list]]:
    """Run a logged query again on the read-only role, through the same guardrails (no LLM)."""
    res = _connection().execute(validate_sql(sql))
    return [d[0].lower() for d in res.description], [[_jsonable(v) for v in r] for r in res.fetchall()[:MAX_ROWS]]


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.WARNING)
    print(json.dumps(ask(" ".join(sys.argv[1:]) or "How many EMERGING alerts are there?"), indent=2, default=str))
