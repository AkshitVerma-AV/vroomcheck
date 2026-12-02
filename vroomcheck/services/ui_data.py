"""Read-only data functions for the redesigned Streamlit app (app/streamlit_app_v2.py).

Plain SELECTs over the same Snowflake connection as vroomcheck.services.queries.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from vroomcheck.services import queries as q

_cache: dict = {}


def cached(key, ttl, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    val = fn()
    _cache[key] = (time.time(), val)
    return val


def rows(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def one(df: pd.DataFrame) -> dict:
    r = rows(df)
    return r[0] if r else {}


def sql(text: str, params=None) -> pd.DataFrame:
    with q.ro() as con:
        return con.execute(text, params or []).df()


# ------------------------------------------------------------------ overview
def overview():
    def build():
        counts = rows(sql("select status, count(*) n from ml.alerts group by 1"))
        fresh = one(sql("""select (select max(received_date) from marts.fct_complaints) as latest_complaint,
                                  (select max(recall_date) from marts.fct_recalls) as latest_recall,
                                  (select count(*) from marts.fct_complaints) as complaints,
                                  (select count(*) from marts.fct_recalls) as recalls"""))
        bt = q.backtest_summary()
        top = sql("""select cluster_id, make, model, min_model_year, max_model_year, size, top_component, keywords,
                            n_crash, n_fire, n_injured, n_deaths, last_3m, recent_max_ratio, priority, status
                     from ml.alerts where status = 'EMERGING' order by priority desc nulls last limit 8""")
        spark = {}
        if not top.empty:
            ids = ",".join("'" + i.replace("'", "") + "'" for i in top.cluster_id)
            m = sql(f"""select cluster_id, month, n from ml.cluster_monthly
                        where cluster_id in ({ids}) and month >= dateadd(month, -30, (select max(month) from ml.cluster_monthly))
                        order by cluster_id, month""")
            for cid, g in m.groupby("cluster_id"):
                spark[cid] = [int(x) for x in g.n]
        top_rows = rows(top)
        for r in top_rows:
            r["spark"] = spark.get(r["cluster_id"], [])
        return {"status_counts": {c["status"]: c["n"] for c in counts}, "freshness": fresh,
                "backtest": bt, "top_emerging": top_rows}
    return cached("overview", 600, build)


# ------------------------------------------------------------------ every vehicle line
def vehicles():
    def build():
        df = sql("""
            with v as (
                select make, model, sum(n_complaints) complaints, sum(n_crashes) crashes, sum(n_fires) fires,
                       sum(n_injured) injured, sum(n_deaths) deaths, sum(n_recalls) recalls,
                       min(model_year) min_my, max(model_year) max_my
                from marts.dim_vehicle where in_model_year_scope group by 1, 2),
            a as (
                select make, model,
                       count_if(status = 'EMERGING') emerging, count_if(status = 'WATCH') watch,
                       count_if(status = 'RECALLED') recalled
                from ml.alerts group by 1, 2)
            select v.*, coalesce(a.emerging, 0) emerging, coalesce(a.watch, 0) watch, coalesce(a.recalled, 0) recalled
            from v left join a using (make, model)
            where v.complaints >= 1
            order by v.complaints desc""")
        return rows(df)
    return cached("vehicles", 1800, build)


def vehicle(make: str, model: str):
    make, model = make.upper(), model.upper()
    key = ("vehicle", make, model)

    def build():
        tot = one(sql("""select sum(n_complaints) complaints, sum(n_crashes) crashes, sum(n_fires) fires,
                                sum(n_injured) injured, sum(n_deaths) deaths, sum(n_recalls) recalls,
                                sum(n_tsbs) tsbs, sum(n_investigations) investigations,
                                min(model_year) min_my, max(model_year) max_my
                         from marts.dim_vehicle where make = ? and model = ? and in_model_year_scope""",
                       [make, model]))
        if not tot or tot.get("complaints") is None:
            return None
        monthly = rows(sql("""select received_month as month, sum(n_complaints) n, sum(harm_points) harm
                              from marts.mart_monthly_signal where make = ? and model = ?
                              group by 1 order by 1""", [make, model]))
        components = rows(sql("""select primary_component component, count(*) complaints,
                                        count_if(received_date >= dateadd(month, -12, (select max(received_date) from marts.fct_complaints))) last_12m,
                                        count_if(is_crash) crashes, count_if(is_fire) fires, sum(injured) injured
                                 from marts.fct_complaints where make = ? and model = ? and in_scope
                                 group by 1 order by 2 desc limit 8""", [make, model]))
        years = rows(sql("""select model_year, count(*) complaints from marts.fct_complaints
                            where make = ? and model = ? and in_scope group by 1 order by 1""", [make, model]))
        recalls = rows(sql("""
            select r.campno, r.recall_date, r.component_tops, r.defect_summary, r.consequence_summary,
                   r.remedy_summary, r.potentially_affected, r.do_not_drive, r.park_outside,
                   r.investigation_id, r.investigation_opened,
                   min(b.model_year) my_from, max(b.model_year) my_to,
                   any_value(bt.flagged_before_recall) flagged, any_value(bt.lead_months) lead_months,
                   any_value(bt.first_alert_month) first_alert_month, any_value(bt.pre_recall_complaints) pre_recall_complaints,
                   any_value(bt.cluster_id) cluster_id
            from marts.bridge_recall_vehicle b join marts.fct_recalls r using (campno)
            left join ml.backtest_results bt on bt.campno = r.campno and bt.detector = 'poisson' and bt.detectable
            where b.make = ? and b.model = ?
            group by all order by r.recall_date desc limit 40""", [make, model]))
        investigations = rows(sql("""
            select distinct i.action_number, i.investigation_type, i.opened_date, i.closed_date, i.campno,
                   i.component_tops, i.subject
            from marts.bridge_investigation_vehicle b join marts.fct_investigations i using (action_number)
            where b.make = ? and b.model = ? order by i.opened_date desc limit 20""", [make, model]))
        alerts = rows(sql("""select cluster_id, status, top_component, keywords, size, min_model_year, max_model_year,
                                    n_crash, n_fire, n_injured, n_deaths, first_spike_month, last_spike_month,
                                    matched_campno, matched_recall_date, priority, affected_model_years, last_3m
                             from ml.alerts where make = ? and model = ?
                             order by (status = 'EMERGING') desc, (status = 'WATCH') desc, priority desc nulls last
                             limit 25""", [make, model]))
        recent = rows(sql("""select odino, received_date, model_year, primary_component, is_crash, is_fire,
                                    injured, deaths, left(narrative, 420) narrative
                             from marts.fct_complaints where make = ? and model = ? and in_scope
                             order by received_date desc limit 6""", [make, model]))
        # complaint series of the clusters behind issues we flagged before their recall (for the focused chart)
        fl = sorted({r["cluster_id"] for r in recalls if r.get("flagged") and (r.get("lead_months") or 0) > 0 and r.get("cluster_id")})
        flagged_monthly, flagged_info = [], {}
        if fl:
            ids = ",".join("'" + i.replace("'", "") + "'" for i in fl)
            flagged_monthly = rows(sql(f"""select cluster_id, month, n, expected_3m from ml.cluster_monthly
                                           where cluster_id in ({ids}) order by cluster_id, month"""))
            flagged_info = {r["cluster_id"]: r for r in rows(sql(f"""select cluster_id, keywords, top_component, size
                                                                    from ml.clusters where cluster_id in ({ids})"""))}
        fresh = one(sql("select max(received_date) latest from marts.fct_complaints"))
        return {"make": make, "model": model, "totals": tot, "monthly": monthly, "components": components,
                "model_years": years, "recalls": recalls, "investigations": investigations, "alerts": alerts,
                "recent_complaints": recent, "flagged_monthly": flagged_monthly, "flagged_info": flagged_info, "data_through": fresh.get("latest")}

    data = cached(key, 900, build)
    return data


def cluster(cluster_id: str):
    c = q.get_cluster(cluster_id)
    if not c:
        return None
    c = json.loads(pd.Series(c).to_json(date_format="iso"))
    monthly = rows(q.cluster_monthly(cluster_id)[["month", "n", "expected_3m", "is_spike", "p_indicator"]])
    comp = rows(q.cluster_complaints(cluster_id, k=6, harmful_extra=3)[
        ["odino", "received_date", "model_year", "is_crash", "is_fire", "injured", "deaths", "narrative", "why"]])
    brief = q.load_brief(cluster_id)
    return {"cluster": c, "monthly": monthly, "complaints": comp, "brief": brief}


# ------------------------------------------------------------------ proof
def proof():
    def build():
        s = q.backtest_summary()
        bt = sql("""select campno, recall_date, component_tops, cluster_id, lead_months, lead_vs_investigation_months,
                           pre_recall_complaints, first_alert_month, flagged_before_recall
                    from ml.backtest_results where detectable and detector = 'poisson'""")
        flagged = bt[bt.flagged_before_recall.astype(bool)]
        edges = [0, 3, 6, 9, 12, 18, 24, 1000]
        labels = ["0-3", "3-6", "6-9", "9-12", "12-18", "18-24", "24+"]
        hist = pd.cut(flagged.lead_months.clip(lower=0), bins=edges, labels=labels, right=False).value_counts().reindex(labels)
        # best catches: biggest lead, with vehicle and what the recall was about
        top = flagged.sort_values("lead_months", ascending=False).head(60)
        info = sql("""select r.campno, r.defect_summary, r.consequence_summary, r.potentially_affected
                      from marts.fct_recalls r""")
        cl = sql("select cluster_id, make, model, min_model_year, max_model_year, size from ml.clusters")
        best = top.merge(info, on="campno", how="left").merge(cl, on="cluster_id", how="left")
        best = best[best.potentially_affected.fillna(0) >= 5000].head(6)
        cmp = q.detector_comparison()
        return {"summary": s, "histogram": [{"bucket": k, "n": int(v)} for k, v in hist.items()],
                "best_catches": rows(best), "detectors": rows(cmp), "n_recalls_total": int(len(bt))}
    return cached("proof", 1800, build)
