"""Vroomcheck MCP server: exposes the warehouse and agents as tools any MCP
client (desktop assistants, IDEs, agents) can call.

Run:  python -m mcp_server.server            (stdio transport)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.mcpserver import MCPServer  # noqa: E402  (mcp >= 2; FastMCP in 1.x)

from vroomcheck.services import queries as q  # noqa: E402

mcp = MCPServer("vroomcheck")
EVAL_RESULTS = Path(__file__).resolve().parents[1] / "app" / "eval_results.json"
ASK_MAX_ROWS = 50


def _records(df, cols=None, n=None):
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    if n:
        df = df.head(n)
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


@mcp.tool()
def list_emerging_defects(make: str | None = None, limit: int = 10) -> list[dict]:
    """Competency Q1: failure patterns rising abnormally fast with no matching recall,
    ranked by priority (volume x spike strength x harm x component severity)."""
    df = q.list_alerts("EMERGING", make=make, limit=limit)
    return _records(df, ["cluster_id", "make", "model", "min_model_year", "max_model_year", "size",
                         "top_component", "keywords", "n_crash", "n_fire", "n_injured", "n_deaths",
                         "first_spike_month", "last_spike_month", "recent_max_ratio", "priority"])


@mcp.tool()
def get_defect_brief(cluster_id: str) -> dict:
    """Return the latest defect brief for a cluster, if one has been written.
    Every claim cites complaint (C-), recall (R-), bulletin (T-) or investigation (I-) IDs.
    "review" says whether an analyst has approved it: only an approved brief is published; any other
    brief is an unreviewed AI draft. This tool never starts an investigation: briefs are written only
    when a person runs one from the Vroomcheck site."""
    brief = q.load_brief(cluster_id)
    if brief is None:
        return {"cluster_id": cluster_id, "brief": None,
                "note": "No brief yet for this alert. Briefs are written only when someone runs an investigation "
                        "from the Vroomcheck site."}
    rev = q.latest_review(brief["run_id"]) if brief.get("run_id") else None
    review = ({"status": "waiting for review", "published": False} if rev is None else
              {"status": rev["decision"], "published": rev["decision"] == "approved", "reviewer": rev["reviewer"],
               "comment": rev.get("comment"), "reviewed_at": str(rev["reviewed_at"])})
    return {**{k: v for k, v in brief.items() if k != "evidence"}, "review": review}


@mcp.tool()
def check_vin(vin: str) -> dict:
    """Competency Q2: decode a VIN (NHTSA vPIC), list official recalls for that vehicle and
    complaint patterns owners report that are not covered by a recall."""
    r = q.vin_check(vin)
    if "error" in r:
        return r
    return {"vehicle": r["vehicle"], "live_recall_count": r["live_recall_count"],
            "recalls": _records(r["recalls"], ["campno", "recall_date", "component_tops", "defect_summary",
                                               "do_not_drive", "park_outside"]),
            "unrecalled_patterns": _records(r["unrecalled_patterns"]),
            "complaints_by_component": _records(r["complaints_by_component"], n=10)}


@mcp.tool()
def similar_past_recalls(cluster_id: str, k: int = 5) -> list[dict]:
    """Competency Q3: past recalls (any manufacturer) most similar to a complaint cluster."""
    df = q.similar_recalls(q.cluster_centroid(cluster_id), k=k)
    return _records(df, ["campno", "recall_date", "makes", "component_tops", "similarity", "defect_summary"])


@mcp.tool()
def backtest_summary() -> dict:
    """Competency Q4: how early would Vroomcheck have flagged past recalls?"""
    return {k: (float(v) if v is not None else None) for k, v in q.backtest_summary().items()}


@mcp.tool()
def search_complaints(query: str, make: str | None = None, model: str | None = None, k: int = 10) -> list[dict]:
    """Semantic search over owner complaint narratives."""
    return _records(q.search_complaints(query, make, model, k))


@mcp.tool()
def ask_vroomcheck(question: str) -> dict:
    """Answer a plain-English question about the Vroomcheck warehouse (complaints, recalls, investigations,
    bulletins, defect clusters, alerts and the back-test) with one read-only SQL query.

    An LLM writes the query, and guardrails check it before it runs:
      * read-only: exactly one SELECT (or WITH ... SELECT) statement, parsed with sqlglot, never a write;
      * allowed data: MARTS and ML tables only (no RAW, STAGING, REF or system views or functions);
      * row limit: at most 200 rows, whatever LIMIT the LLM wrote;
    and it runs on the read-only Snowflake role, so even a missed query could not change anything.
    A Snowflake error or a rejected query is sent back to the LLM (at most 2 retries).

    status is "answered", "unanswerable" (the data cannot answer it; nothing is guessed), "refused"
    (it asks to change data) or "failed". The answer uses only numbers from the returned rows. rows holds
    at most 50 rows (rows_total says how many came back). Every step is logged to ML.AGENT_RUNS under
    run_id. A question costs about 2,600 LLM tokens (about $0.0065 on gpt-6.2-sol)."""
    from vroomcheck.agents.ask import ask

    r = ask(question)
    return {"answer": r["answer"], "status": r["status"], "sql": r["sql"], "columns": r["columns"],
            "rows": r["rows"][:ASK_MAX_ROWS], "rows_total": len(r["rows"]), "attempts": r["attempts"],
            "run_id": r["run_id"]}


@mcp.tool()
def review_queue(limit: int = 20) -> list[dict]:
    """AI briefs waiting for an analyst's review, newest first. A brief only counts as published once an
    analyst approves it on the dashboard's Review queue; until then it is an unreviewed AI draft."""
    df = q.review_queue(max(limit, 1) * 3)
    df = df[df.review_status == "waiting"].head(limit)
    return _records(df, ["run_id", "cluster_id", "vehicle", "title", "risk_level", "agent", "saved_at",
                         "verified", "rejected", "summary", "recommended_action"])


def _rate(v) -> float | None:
    return round(float(v), 3) if v is not None else None


@mcp.tool()
def evaluation_summary() -> dict:
    """Headline numbers from the last agent evaluation (app/eval_results.json, written by
    scripts/evaluate_agents.py): how many published claims an independent judge found supported and
    on-topic, how many planted mistakes the verifier caught, how often the Investigator found the recall
    that later followed, and the cost and speed of an investigation. Reads a file; no LLM call."""
    try:
        ev = json.loads(EVAL_RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"error": "No evaluation yet: run python scripts/evaluate_agents.py to create app/eval_results.json."}
    jc, vc, ra = ev.get("judged_claims", {}), ev.get("verifier_catch", {}), ev.get("recalled_alerts", {})
    rb, cs = ev.get("recalled_alerts_before", {}), ev.get("cost_speed", {})
    after, before = jc.get("after relevance check", {}), jc.get("before relevance check", {})
    sol = cs.get("openai") or cs.get("free") or {}
    catch = vc.get("OpenAI verifier") or next((v for k, v in vc.items() if k != "rows"), {})
    n = ra.get("sample", 0)
    return {
        "generated_at": ev.get("generated_at"),
        "judge_model": jc.get("judge_model"),
        "claims_supported_rate": _rate(after.get("supported_rate")),
        "claims_supported_rate_before": _rate(before.get("supported_rate")),
        "cited_records_on_topic_rate": _rate(after.get("relevant_rate")),
        "cited_records_on_topic_rate_before": _rate(before.get("relevant_rate")),
        "planted_mistakes_caught_rate": _rate(catch.get("catch_rate")),
        "correct_claims_wrongly_rejected_rate": _rate(catch.get("false_rejection_rate")),
        "recalled_alerts_sample": n,
        "recalled_alerts_recall_found": round(ra.get("recall_found_rate", 0) * n),
        "recalled_alerts_recall_found_before": round(rb.get("recall_found_rate", 0) * n),
        "investigation_mean_cost_dollars": _rate(sol.get("mean_cost")),
        "investigation_median_seconds": _rate(sol.get("median_seconds")),
    }


if __name__ == "__main__":
    mcp.run()
