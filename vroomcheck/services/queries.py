"""Read-side service layer shared by the Streamlit dashboard, the MCP server and
the agents. It reads Snowflake (database VROOMCHECK: MARTS, ML, RAW) through one
long-lived connection, and stores the agents' briefs in ML.BRIEFS.
"""
from __future__ import annotations

import json
from contextlib import contextmanager

import numpy as np
import pandas as pd
import requests

from vroomcheck import config
from vroomcheck.db import shared_connection, table_exists


@contextmanager
def ro():
    yield shared_connection()


def _vec_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + f"]::vector(float, {config.EMBED_DIM})"


# ------------------------------------------------------------------ overview
def layer_counts() -> pd.DataFrame:
    tables = [
        ("raw", "raw_complaints"), ("raw", "raw_recalls"), ("raw", "raw_investigations"), ("raw", "raw_tsbs"),
        ("marts", "fct_complaints"), ("marts", "fct_recalls"), ("marts", "fct_investigations"),
        ("marts", "fct_tsbs"), ("marts", "dim_vehicle"), ("marts", "dim_component"),
        ("ml", "complaint_embeddings"), ("ml", "recall_embeddings"), ("ml", "clusters"),
        ("ml", "cluster_members"), ("ml", "alerts"), ("ml", "backtest_results"),
        ("ml", "vehicle_component_indicator"), ("ml", "indicator_events"), ("ml", "cluster_model_years"),
    ]
    rows = []
    with ro() as con:
        existing = {(s.lower(), t.lower()) for s, t in con.execute(
            "select table_schema, table_name from information_schema.tables").fetchall()}
        for s, t in tables:
            n = con.execute(f"select count(*) from {s}.{t}").fetchone()[0] if (s, t) in existing else None
            rows.append({"layer": s, "table": t, "rows": n})
    return pd.DataFrame(rows)


def dq_results() -> pd.DataFrame:
    with ro() as con:
        return con.execute("""select * from raw._dq_results
                              qualify run_at = max(run_at) over () order by dataset, check_name""").df()


def data_freshness() -> dict:
    with ro() as con:
        return con.execute("""select (select max(received_date) from marts.fct_complaints) as latest_complaint,
                                     (select max(recall_date) from marts.fct_recalls)       as latest_recall,
                                     (select max(_loaded_at) from raw.raw_complaints)      as loaded_at""").df().iloc[0].to_dict()


# ------------------------------------------------------------------ alerts / clusters
def list_alerts(status: str | None = "EMERGING", make: str | None = None, limit: int = 50) -> pd.DataFrame:
    where, params = ["1=1"], []
    if status:
        where.append("status = ?"); params.append(status)
    if make:
        where.append("make = ?"); params.append(make.upper())
    with ro() as con:
        return con.execute(f"""select * from ml.alerts where {' and '.join(where)}
                               order by priority desc nulls last limit {int(limit)}""", params).df()


def get_cluster(cluster_id: str) -> dict | None:
    with ro() as con:
        df = con.execute("""select a.*, c.cohesion, c.component_purity, c.first_received, c.last_received
                            from ml.alerts a join ml.clusters c using (cluster_id)
                            where cluster_id = ?""", [cluster_id]).df()
    return None if df.empty else df.iloc[0].to_dict()


def cluster_centroid(cluster_id: str) -> np.ndarray:
    with ro() as con:
        v = con.execute("select centroid::array from ml.clusters where cluster_id = ?", [cluster_id]).fetchone()[0]
    return np.asarray(json.loads(v) if isinstance(v, str) else v, dtype=np.float32)


def cluster_monthly(cluster_id: str) -> pd.DataFrame:
    with ro() as con:
        return con.execute("select * from ml.cluster_monthly where cluster_id = ? order by month",
                           [cluster_id]).df()


def cluster_complaints(cluster_id: str, k: int = 8, harmful_extra: int = 4) -> pd.DataFrame:
    """Most representative complaints (closest to centroid) plus the most harmful ones."""
    with ro() as con:
        return con.execute(f"""
            with m as (
                select c.odino, c.received_date, c.model_year, c.primary_component, c.is_crash, c.is_fire,
                       c.injured, c.deaths, c.miles, c.harm_score, c.narrative, m.centroid_similarity
                from ml.cluster_members m join marts.fct_complaints c using (odino)
                where m.cluster_id = ?
            ),
            rep as (select *, 'representative' as why from m order by centroid_similarity desc limit {int(k)}),
            harm as (select *, 'highest harm' as why from m where odino not in (select odino from rep)
                     and harm_score > 1 order by harm_score desc, centroid_similarity desc limit {int(harmful_extra)})
            select * from rep union all select * from harm
        """, [cluster_id]).df()


def _hits_frame(hits: list[tuple[str, float]], id_col: str) -> pd.DataFrame:
    return pd.DataFrame(hits, columns=[id_col, "similarity"])


def similar_recalls(vec: np.ndarray, k: int = 5, make: str | None = None) -> pd.DataFrame:
    """Past passenger-vehicle recalls most similar to a defect vector (Pinecone, or Snowflake as fallback)."""
    from vroomcheck.services import vector_store

    hits = vector_store.search("recalls", vec, k=k, filter={"make": make})
    cols = ["campno", "recall_date", "makes", "component_tops", "potentially_affected", "defect_summary",
            "consequence_summary", "remedy_summary", "investigation_id", "similarity"]
    if not hits:
        return pd.DataFrame(columns=cols)
    ids = [h[0] for h in hits]
    with ro() as con:
        rows = con.execute(f"""
            select r.campno, r.recall_date, r.makes, r.component_tops, r.potentially_affected,
                   r.defect_summary, r.consequence_summary, r.remedy_summary, r.investigation_id
            from marts.fct_recalls r where r.campno in ({",".join("?" * len(ids))})""", ids).df()
    out = _hits_frame(hits, "campno").merge(rows, on="campno", how="inner")
    return out.sort_values("similarity", ascending=False)[cols].reset_index(drop=True)


def cluster_recall_matches(cluster_id: str) -> pd.DataFrame:
    with ro() as con:
        return con.execute("""select m.*, r.defect_summary from ml.cluster_recall_match m
                              join marts.fct_recalls r using (campno)
                              where cluster_id = ? order by rank""", [cluster_id]).df()


def related_tsbs(make: str, model: str, y0: int, y1: int, component: str | None, limit: int = 200) -> pd.DataFrame:
    with ro() as con:
        return con.execute(f"""
            select distinct t.nhtsa_id, t.tsb_document_id, t.communication_date, t.communication_type,
                   t.component_tops, t.summary
            from marts.bridge_tsb_vehicle b join marts.fct_tsbs t using (nhtsa_id)
            where b.make = ? and b.model = ? and b.model_year between ? and ?
              and (? is null or b.component_top = ?)
              and t.communication_type not ilike '%emission%'
            order by t.communication_date desc limit {int(limit)}
        """, [make, model, y0, y1, component, component]).df()


def related_investigations(make: str, model: str, y0: int, y1: int) -> pd.DataFrame:
    with ro() as con:
        return con.execute("""
            select distinct i.action_number, i.investigation_type, i.opened_date, i.closed_date, i.campno,
                   i.component_tops, i.subject, left(i.summary, 1200) as summary
            from marts.bridge_investigation_vehicle b join marts.fct_investigations i using (action_number)
            where b.make = ? and b.model = ? and b.model_year between ? and ?
            order by i.opened_date desc
        """, [make, model, y0, y1]).df()


def search_complaints(query: str, make: str | None = None, model: str | None = None, k: int = 10) -> pd.DataFrame:
    """Complaints whose narrative is closest in meaning to the query (Pinecone, or Snowflake as fallback)."""
    from vroomcheck.detection.embed import embed_texts
    from vroomcheck.services import vector_store

    vec = embed_texts([query.lower()])[0]
    hits = vector_store.search("complaints", vec, k=k, filter={"make": make, "model": model})
    cols = ["odino", "make", "model", "model_year", "received_date", "primary_component", "narrative",
            "similarity", "cluster_id"]
    if not hits:
        return pd.DataFrame(columns=cols)
    ids = [h[0] for h in hits]
    with ro() as con:
        rows = con.execute(f"""
            select c.odino, c.make, c.model, c.model_year, c.received_date, c.primary_component,
                   left(c.narrative, 500) as narrative, m.cluster_id
            from marts.fct_complaints c left join ml.cluster_members m using (odino)
            where c.odino in ({",".join("?" * len(ids))})""", ids).df()
    out = _hits_frame(hits, "odino").merge(rows, on="odino", how="inner")
    return out.sort_values("similarity", ascending=False)[cols].reset_index(drop=True)


# ------------------------------------------------------------------ VIN check (competency Q2)
def decode_vin(vin: str) -> dict:
    r = requests.get(config.VPIC_DECODE_URL.format(vin=vin.strip()), timeout=20)
    r.raise_for_status()
    res = r.json()["Results"][0]
    return {"vin": vin.upper(), "make": (res.get("Make") or "").upper(), "model": (res.get("Model") or "").upper(),
            "model_year": int(res["ModelYear"]) if res.get("ModelYear") else None,
            "body_class": res.get("BodyClass"), "plant": res.get("PlantCountry"),
            "error_code": res.get("ErrorCode"), "error_text": res.get("ErrorText")}


def live_recalls(make: str, model: str, year: int) -> list[dict]:
    try:
        r = requests.get(config.RECALLS_API_URL, params={"make": make, "model": model, "modelYear": year},
                         timeout=20)
        r.raise_for_status()
        return r.json().get("results", [])
    except Exception:
        return []


def _resolve_model(con, make: str, model: str) -> str:
    """vPIC model names can differ slightly from NHTSA complaint names (e.g. 'SILVERADO' vs 'SILVERADO 1500')."""
    hit = con.execute("select model from marts.dim_vehicle where make = ? and model = ? limit 1",
                      [make, model]).fetchone()
    if hit:
        return hit[0]
    hit = con.execute("""select model, sum(n_complaints) n from marts.dim_vehicle
                         where make = ? and (model like ? || '%' or ? like model || '%')
                         group by 1 order by n desc limit 1""", [make, model, model]).fetchone()
    return hit[0] if hit else model


def vin_check(vin: str) -> dict:
    v = decode_vin(vin)
    if not v["make"] or not v["model_year"]:
        return {"vehicle": v, "error": "VIN could not be decoded"}
    with ro() as con:
        model = _resolve_model(con, v["make"], v["model"])
        v["warehouse_model"] = model
        recalls = con.execute("""
            select distinct r.campno, r.recall_date, r.component_tops, r.defect_summary, r.consequence_summary,
                   r.remedy_summary, r.do_not_drive, r.park_outside
            from marts.bridge_recall_vehicle b join marts.fct_recalls r using (campno)
            where b.make = ? and b.model = ? and b.model_year = ?
            order by r.recall_date desc""", [v["make"], model, v["model_year"]]).df()
        unrecalled = con.execute("""
            select cluster_id, status, top_component, keywords, size, n_crash, n_fire, n_injured,
                   first_spike_month, last_spike_month, priority
            from ml.alerts
            where make = ? and model = ? and ? between min_model_year and max_model_year
              and status in ('EMERGING', 'WATCH')
            order by (status = 'EMERGING') desc, priority desc nulls last limit 15""",
                                 [v["make"], model, v["model_year"]]).df()
        by_component = con.execute("""
            select primary_component as component, count(*) as complaints,
                   count_if(is_crash) as crashes, count_if(is_fire) as fires, sum(injured) as injured
            from marts.fct_complaints where make = ? and model = ? and model_year = ?
            group by 1 order by 2 desc""", [v["make"], model, v["model_year"]]).df()
    return {"vehicle": v, "recalls": recalls, "live_recall_count": len(live_recalls(v["make"], v["model"], v["model_year"])),
            "unrecalled_patterns": unrecalled, "complaints_by_component": by_component}


# ------------------------------------------------------------------ back-test (competency Q4)
def backtest_results() -> pd.DataFrame:
    with ro() as con:
        return con.execute("select * from ml.backtest_results order by recall_date desc").df()


def backtest_summary() -> dict:
    with ro() as con:
        s = con.execute("""
            select count(*) as recalls_in_scope,
                   count_if(detectable) as recalls_detectable,
                   count_if(detectable and flagged_before_recall) as flagged_early,
                   median(iff(detectable and flagged_before_recall, lead_months, null)) as median_lead_months,
                   median(iff(detectable and flagged_before_recall, lead_vs_investigation_months, null))
                       as median_lead_vs_investigation_months
            from ml.backtest_results""").df().iloc[0].to_dict()
    s["pct_flagged_of_detectable"] = round(100 * s["flagged_early"] / max(s["recalls_detectable"], 1), 1)
    return s


# ------------------------------------------------------------------ ESV26-289 method
def indicator_series(component: str, vehicles: list[tuple[str, str]]) -> pd.DataFrame:
    """Trailing-year complaints and the paper's P-indicator for some vehicle lines, one component."""
    if not vehicles:
        return pd.DataFrame()
    pairs = " or ".join("(make = ? and model = ?)" for _ in vehicles)
    params = [component] + [x for v in vehicles for x in v]
    with ro() as con:
        return con.execute(f"""
            select make, model, month, n_12m, p_indicator, is_elevated
            from ml.vehicle_component_indicator
            where component = ? and ({pairs})
            order by make, model, month""", params).df()


def indicator_components() -> list[str]:
    with ro() as con:
        return [r[0] for r in con.execute("""select component from ml.vehicle_component_indicator
                                             group by 1 order by sum(n) desc""").fetchall()]


def indicator_vehicles(component: str) -> pd.DataFrame:
    """Vehicle lines with complaints about a component, busiest first, with how often the paper flags them."""
    with ro() as con:
        return con.execute("""
            select make, model, sum(n) as complaints, count_if(is_elevated) as elevated_months
            from ml.vehicle_component_indicator where component = ?
            group by 1, 2 order by complaints desc""", [component]).df()


def cluster_model_years(cluster_id: str) -> pd.DataFrame:
    with ro() as con:
        return con.execute("select * from ml.cluster_model_years where cluster_id = ? order by model_year",
                           [cluster_id]).df()


def detector_comparison() -> pd.DataFrame:
    with ro() as con:
        if not table_exists(con, "ml", "detector_comparison"):
            return pd.DataFrame()
        return con.execute("select * from ml.detector_comparison").df()


def model_year_accuracy() -> pd.DataFrame:
    from vroomcheck.detection.model_years import evaluate_model_years
    with ro() as con:
        ev = evaluate_model_years(con)
    if ev.empty:
        return ev
    return (ev.groupby("method")[["years_named", "precision", "recall", "jaccard"]].mean().round(3)
              .reset_index())


# ------------------------------------------------------------------ briefs
_TABLES_PRESENT: set[str] = set()


def _create_if_missing(con, table: str, ddl: str) -> None:
    """Run `ddl` only if ml.<table> does not exist yet, checked once per process.

    Snowflake needs CREATE TABLE on the schema even for `create table if not exists` on a table that is
    already there, and the hosted dashboard's read-only role does not have it."""
    if table in _TABLES_PRESENT:
        return
    if not table_exists(con, "ml", table):
        con.execute(ddl)
    _TABLES_PRESENT.add(table)


def _ensure_briefs(con) -> None:
    _create_if_missing(con, "briefs", """create table if not exists ml.briefs
                   (cluster_id varchar primary key, brief variant, saved_at timestamp_ntz)""")


def load_brief(cluster_id: str) -> dict | None:
    with ro() as con:
        _ensure_briefs(con)
        row = con.execute("select brief from ml.briefs where cluster_id = ?", [cluster_id]).fetchone()
    return json.loads(row[0]) if row else None


def _ensure_brief_runs(con) -> None:
    # Every run's brief, kept so a past run can be replayed with the brief it actually produced
    # (ML.BRIEFS holds only the latest brief per alert, which the dashboard and MCP tools show).
    _create_if_missing(con, "brief_runs", """create table if not exists ml.brief_runs
                   (run_id varchar primary key, cluster_id varchar, brief variant, saved_at timestamp_ntz)""")


def save_brief(cluster_id: str, brief: dict) -> None:
    payload = json.dumps(brief, default=str)
    with ro() as con:
        _ensure_briefs(con)
        con.execute("""merge into ml.briefs t
                       using (select ? as cluster_id, parse_json(?) as brief) s on t.cluster_id = s.cluster_id
                       when matched then update set brief = s.brief, saved_at = current_timestamp()
                       when not matched then insert (cluster_id, brief, saved_at)
                                             values (s.cluster_id, s.brief, current_timestamp())""",
                    [cluster_id, payload])
        if brief.get("run_id"):
            _ensure_brief_runs(con)
            con.execute("""merge into ml.brief_runs t
                           using (select ? as run_id, ? as cluster_id, parse_json(?) as brief) s
                           on t.run_id = s.run_id
                           when matched then update set brief = s.brief, saved_at = current_timestamp()
                           when not matched then insert (run_id, cluster_id, brief, saved_at)
                                                 values (s.run_id, s.cluster_id, s.brief, current_timestamp())""",
                        [brief["run_id"], cluster_id, payload])


def load_run_brief(run_id: str) -> dict | None:
    """The brief a specific agent run produced, or None if it was not kept (runs before 2 Dec 2026)."""
    with ro() as con:
        _ensure_brief_runs(con)
        row = con.execute("select brief from ml.brief_runs where run_id = ?", [run_id]).fetchone()
    return json.loads(row[0]) if row else None


def _ensure_brief_reviews(con) -> None:
    # One row per analyst decision on a brief: approved (published), rejected, or sent back for a new
    # investigation (follow_up_run_id is that investigation's run).
    _create_if_missing(con, "brief_reviews", """create table if not exists ml.brief_reviews
                   (review_id varchar, run_id varchar, cluster_id varchar, decision varchar, comment varchar,
                    reviewer varchar, follow_up_run_id varchar,
                    reviewed_at timestamp_ntz default current_timestamp())""")


def save_review(r: dict) -> None:
    with ro() as con:
        _ensure_brief_reviews(con)
        con.execute("""insert into ml.brief_reviews
                       (review_id, run_id, cluster_id, decision, comment, reviewer, follow_up_run_id, reviewed_at)
                       select ?, ?, ?, ?, ?, ?, ?, current_timestamp()""",
                    [r["review_id"], r["run_id"], r["cluster_id"], r["decision"], r.get("comment"),
                     r["reviewer"], r.get("follow_up_run_id")])


def set_review_follow_up(review_id: str, follow_up_run_id: str) -> None:
    with ro() as con:
        con.execute("update ml.brief_reviews set follow_up_run_id = ? where review_id = ?",
                    [follow_up_run_id, review_id])


def latest_review(run_id: str) -> dict | None:
    """The most recent decision on one brief, or None if nobody has reviewed it yet."""
    with ro() as con:
        _ensure_brief_reviews(con)
        df = con.execute("""select review_id, decision, comment, reviewer, follow_up_run_id, reviewed_at
                            from ml.brief_reviews where run_id = ? order by reviewed_at desc limit 1""",
                         [run_id]).df()
    return None if df.empty else df.iloc[0].to_dict()


def review_history(limit: int = 50) -> pd.DataFrame:
    with ro() as con:
        _ensure_brief_reviews(con)
        return con.execute(f"""select reviewed_at, reviewer, decision, cluster_id, run_id, comment, follow_up_run_id
                               from ml.brief_reviews order by reviewed_at desc limit {int(limit)}""").df()


def review_queue(limit: int = 30) -> pd.DataFrame:
    """The newest brief for each alert, newest first, with its latest review decision (none = waiting),
    for the Review queue page. The brief's main fields come back as columns; claims as a JSON list."""
    with ro() as con:
        _ensure_brief_runs(con)
        _ensure_brief_reviews(con)
        return con.execute(f"""
            with rev as (select * from ml.brief_reviews
                         qualify row_number() over (partition by run_id order by reviewed_at desc) = 1)
            select b.run_id, b.cluster_id, b.saved_at,
                   coalesce(rev.decision, 'waiting') as review_status, rev.comment as review_comment,
                   rev.reviewer, rev.reviewed_at, rev.follow_up_run_id,
                   brief:title::string as title, brief:risk_level::string as risk_level,
                   brief:vehicle::string as vehicle, coalesce(brief:agent::string, 'quick brief') as agent,
                   brief:summary::string as summary, brief:recommended_action::string as recommended_action,
                   to_json(brief:claims) as claims, array_size(brief:claims) as verified,
                   array_size(brief:rejected_claims) as rejected, brief:generated_by::string as generated_by,
                   brief:requested_by::string as requested_by, brief:guidance::string as guidance
            from ml.brief_runs b left join rev on rev.run_id = b.run_id
            where coalesce(b.brief:requested_by::string, '') not like 'evaluation%'   -- test runs, not for review
            qualify row_number() over (partition by b.cluster_id order by b.saved_at desc) = 1
            order by b.saved_at desc limit {int(limit)}""").df()


def latest_brief_times() -> dict[str, pd.Timestamp]:
    """When each alert's newest brief was saved (the Supervisor skips alerts with a fresh one)."""
    with ro() as con:
        _ensure_brief_runs(con)
        df = con.execute("select cluster_id, max(saved_at) as saved_at from ml.brief_runs group by cluster_id").df()
    return dict(zip(df.cluster_id, pd.to_datetime(df.saved_at)))


def investigations_today() -> int:
    """Investigations started since midnight (warehouse time), for the Supervisor's daily cap."""
    with ro() as con:
        return int(con.execute("""select count(distinct run_id) from ml.agent_runs
                                  where step = 1 and run_id like 'investigate-%'
                                    and created_at >= current_date()""").fetchone()[0])


def supervisor_runs(limit: int = 5) -> pd.DataFrame:
    """The latest Supervisor runs, newest first, with each run's steps as rows."""
    with ro() as con:
        return con.execute(f"""
            select run_id, step, agent, tool, input, output_summary, tokens_in, tokens_out, seconds, status,
                   created_at
            from ml.agent_runs
            where run_id in (select run_id from ml.agent_runs where run_id like 'supervise-%'
                             group by run_id order by max(created_at) desc limit {int(limit)})
            order by created_at desc, step""").df()


# ------------------------------------------------------------------ agent runs (Agent Console)
def list_runs(cluster_id: str, limit: int = 20) -> pd.DataFrame:
    """Past agent runs for one alert, newest first, with their total tokens and seconds."""
    with ro() as con:
        return con.execute(f"""
            select run_id, min(created_at) as started_at, count(*) as steps,
                   sum(tokens_in + tokens_out) as tokens, round(sum(seconds), 1) as seconds
            from ml.agent_runs
            where run_id in (select run_id from ml.agent_runs
                             where step = 1 and input:cluster_id::string = ?)
            group by run_id order by started_at desc limit {int(limit)}""", [cluster_id]).df()


def run_steps(run_id: str) -> pd.DataFrame:
    """Every logged step of one agent run, in order."""
    with ro() as con:
        return con.execute("""select step, agent, tool, input, output_summary, tokens_in, tokens_out,
                                     seconds, status, error, created_at
                              from ml.agent_runs where run_id = ? order by step""", [run_id]).df()
