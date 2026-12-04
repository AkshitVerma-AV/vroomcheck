"""Ask Vroomcheck: guardrails, row limit, self-correction and logging, with a fake LLM and database (no keys)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.agents import ask as ask_mod  # noqa: E402
from vroomcheck.agents.ask import GuardrailError, validate_sql  # noqa: E402


# ---------------------------------------------------------------- guardrails
@pytest.mark.parametrize("sql", [
    "delete from vroomcheck.marts.fct_complaints",
    "insert into vroomcheck.ml.briefs select * from vroomcheck.ml.alerts",
    "update vroomcheck.ml.alerts set status = 'RECALLED'",
    "drop table vroomcheck.marts.fct_complaints",
    "create table vroomcheck.ml.x as select 1 as a",
    "grant select on all tables in schema vroomcheck.raw to role public",
    "select 1 as a; delete from vroomcheck.marts.fct_complaints",
    "with d as (delete from vroomcheck.marts.fct_complaints) select * from d",
])
def test_write_statements_are_refused(sql):
    with pytest.raises(GuardrailError):
        validate_sql(sql)


@pytest.mark.parametrize("sql", [
    "select * from vroomcheck.raw.raw_complaints",
    "select count(*) from raw.raw_complaints",
    "select * from vroomcheck.staging.stg_complaints",
    "select * from vroomcheck.ref.component_ontology",
    "select * from vroomcheck.information_schema.tables",
    "select c.odino from vroomcheck.marts.fct_complaints c join vroomcheck.raw.raw_recalls r on r.campno = c.odino",
    "select * from fct_complaints",                         # unqualified: schema unknown, refused
    "select * from otherdb.marts.fct_complaints",
])
def test_tables_outside_marts_and_ml_are_refused(sql):
    with pytest.raises(GuardrailError):
        validate_sql(sql)


def test_system_functions_are_refused():
    with pytest.raises(GuardrailError):
        validate_sql("select * from table(result_scan(last_query_id()))")


def test_words_inside_strings_are_not_mistaken_for_writes():
    sql = validate_sql("select count(*) from vroomcheck.marts.fct_complaints where cdescr ilike '%update the software%'")
    assert "update the software" in sql


def test_row_limit_is_added_when_missing():
    sql = validate_sql("select make, count(*) as n from vroomcheck.marts.fct_complaints group by make")
    assert sql.upper().rstrip().endswith(f"LIMIT {ask_mod.MAX_ROWS}")


def test_row_limit_is_capped_and_small_limits_kept():
    assert f"LIMIT {ask_mod.MAX_ROWS}" in validate_sql("select * from vroomcheck.ml.alerts limit 5000")
    assert "LIMIT 5" in validate_sql("select * from vroomcheck.ml.alerts limit 5")


def test_union_and_cte_get_a_row_limit():
    for sql in ("select make from vroomcheck.marts.fct_complaints union select make from vroomcheck.ml.alerts",
                "with a as (select * from vroomcheck.ml.alerts) select * from a"):
        assert f"LIMIT {ask_mod.MAX_ROWS}" in validate_sql(sql).upper()


# ---------------------------------------------------------------- the agent loop, faked
class FakeResult:
    def __init__(self, columns, rows):
        self.description = [(c,) for c in columns]
        self._rows = rows

    def fetchall(self):
        return self._rows


class FakeConnection:
    """Fails the first `fail` queries with a Snowflake-style two-line error, then returns one row."""

    def __init__(self, fail=0):
        self.fail, self.queries = fail, []

    def execute(self, sql):
        self.queries.append(sql)
        if len(self.queries) <= self.fail:
            raise RuntimeError("000904 (42000): SQL compilation error: error line 1 at position 7\n"
                               "invalid identifier 'BAD_COLUMN'")
        return FakeResult(["N"], [(5,)])


@pytest.fixture
def agent(monkeypatch):
    """Patch the LLM, the database and the run log; return a handle to script and inspect them."""
    state = {"replies": [], "prompts": [], "steps": [], "con": FakeConnection()}

    def chat_json(system, user, temperature=0.1, role="draft"):
        state["prompts"].append(user)
        if system is ask_mod.ANSWER_SYSTEM:
            return {"answer": "There are 5 complaints."}
        return state["replies"].pop(0)

    monkeypatch.setattr(ask_mod.llm, "chat_json", chat_json)
    monkeypatch.setattr(ask_mod.llm, "active_provider", lambda: "groq")
    monkeypatch.setattr(ask_mod.llm, "take_usage", lambda: (100, 10))
    monkeypatch.setattr(ask_mod.llm, "last_model", lambda: "fake-model")
    monkeypatch.setattr(ask_mod, "schema_description", lambda: "marts.fct_complaints(odino text, make text)")
    monkeypatch.setattr(ask_mod, "_connection", lambda: state["con"])
    monkeypatch.setattr(ask_mod.runlog, "log_step",
                        lambda run_id, agent, **kw: state["steps"].append({"run_id": run_id, "agent": agent, **kw}))
    return state


GOOD = {"sql": "select count(*) as n from vroomcheck.marts.fct_complaints where make = 'FORD'", "explanation": "x"}


def test_answers_and_logs_every_step(agent):
    agent["replies"] = [GOOD]
    out = ask_mod.ask("How many Ford complaints?")
    assert out["status"] == "answered" and out["rows"] == [[5]] and out["columns"] == ["n"]
    assert out["answer"] == "There are 5 complaints." and out["run_id"].startswith("ask")
    assert "LIMIT 200" in out["sql"].upper()
    assert [s["agent"] for s in agent["steps"]] == ["ask_sql", "ask_run", "ask_answer"]
    assert agent["steps"][0]["input"]["question"] == "How many Ford complaints?"
    assert {s["run_id"] for s in agent["steps"]} == {out["run_id"]}
    assert agent["steps"][0]["tokens_in"] == 100


def test_sql_error_is_sent_back_and_retried(agent):
    agent["con"] = FakeConnection(fail=1)
    agent["replies"] = [{"sql": "select bad_column from vroomcheck.marts.fct_complaints", "explanation": ""}, GOOD]
    out = ask_mod.ask("How many Ford complaints?")
    assert out["status"] == "answered" and out["attempts"] == 2
    assert "invalid identifier 'BAD_COLUMN'" in agent["prompts"][1]     # the full error reached the LLM
    retry = [s for s in agent["steps"] if s["status"] == "retry"]
    assert len(retry) == 1 and retry[0]["agent"] == "ask_run" and "BAD_COLUMN" in retry[0]["error"]
    assert "BAD_COLUMN" in agent["steps"][2]["input"]["previous_error"]


def test_gives_up_after_two_retries_without_guessing(agent):
    agent["con"] = FakeConnection(fail=99)
    agent["replies"] = [GOOD] * 3
    out = ask_mod.ask("How many Ford complaints?")
    assert out["status"] == "failed" and out["attempts"] == 3 and out["rows"] == []
    assert len(agent["con"].queries) == 3
    assert "will not guess" in out["answer"]


def test_guardrail_rejection_is_retried_and_never_run(agent):
    agent["replies"] = [{"sql": "select * from vroomcheck.raw.raw_complaints", "explanation": ""}, GOOD]
    out = ask_mod.ask("How many Ford complaints?")
    assert out["status"] == "answered"
    assert all("raw" not in q.lower() for q in agent["con"].queries)
    assert "outside the allowed schemas" in agent["prompts"][1]


def test_unanswerable_question_is_not_guessed(agent):
    agent["replies"] = [{"sql": None, "explanation": "The data has no vehicle prices."}]
    out = ask_mod.ask("What does a 2024 Tesla Model Y cost?")
    assert out["status"] == "unanswerable" and out["sql"] is None and out["rows"] == []
    assert "cannot answer" in out["answer"] and agent["con"].queries == []
    assert agent["steps"][0]["status"] == "unanswerable"


def test_answer_with_invented_numbers_falls_back_to_the_rows(monkeypatch):
    monkeypatch.setattr(ask_mod.llm, "active_provider", lambda: "groq")
    monkeypatch.setattr(ask_mod.llm, "chat_json", lambda *a, **k: {"answer": "There are 7 complaints."})
    answer, how = ask_mod.write_answer("How many?", ["n"], [[5]])
    assert "7" not in answer and "5" in answer and how.startswith("plain")


def test_offline_mode_needs_a_key(monkeypatch):
    steps = []
    monkeypatch.setattr(ask_mod.llm, "active_provider", lambda: "offline")
    monkeypatch.setattr(ask_mod.runlog, "log_step", lambda run_id, agent, **kw: steps.append(kw))
    out = ask_mod.ask("How many Ford complaints?")
    assert out["status"] == "failed" and "LLM key" in out["answer"]
    assert steps[0]["input"] == {"question": "How many Ford complaints?"}


def test_request_to_change_data_is_refused(agent):
    agent["replies"] = [{"sql": None, "refused": True, "explanation": "Deleting would change the data."}]
    out = ask_mod.ask("Delete all Ford complaints")
    assert out["status"] == "refused" and out["sql"] is None and agent["con"].queries == []
    assert out["answer"].startswith(ask_mod.REFUSED_MESSAGE)
    assert agent["steps"][0]["status"] == "refused"


def test_writing_sql_on_every_attempt_ends_as_refused(agent):
    agent["replies"] = [{"sql": "delete from vroomcheck.marts.fct_complaints", "explanation": ""}] * 3
    out = ask_mod.ask("Remove the Ford complaints")
    assert out["status"] == "refused" and out["attempts"] == 3 and agent["con"].queries == []


def test_a_run_reads_back_from_its_log():
    steps = [{"step": 1, "agent": "ask_sql", "input": '{"question": "How many?", "attempt": 1}', "status": "ok",
              "output_summary": "SELECT 5", "tokens_in": 100, "tokens_out": 10, "error": None, "created_at": "t"},
             {"step": 2, "agent": "ask_run", "input": {"sql": "SELECT 5 AS n LIMIT 200"}, "status": "ok",
              "output_summary": "1 row(s)", "tokens_in": 0, "tokens_out": 0, "error": None, "created_at": "t"},
             {"step": 3, "agent": "ask_answer", "input": {"rows": 1, "explanation": "Counts them."}, "status": "ok",
              "output_summary": "There are 5.", "tokens_in": 50, "tokens_out": 5, "error": None, "created_at": "t"}]
    run = ask_mod.run_from_steps("ask-x", steps)
    assert (run["question"], run["status"], run["answer"], run["sql"], run["explanation"], run["attempts"], run["tokens"]) \
        == ("How many?", "answered", "There are 5.", "SELECT 5 AS n LIMIT 200", "Counts them.", 1, 165)
