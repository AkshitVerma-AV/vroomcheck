"""Tool library for the Vroomcheck agents.

Each tool is a plain Python function with validated, typed inputs and a hard cap on rows, so an
LLM can call it safely. Tools query Snowflake with the read-only VROOMCHECK_READER role (they can
read MARTS and ML but change nothing), use Pinecone for semantic search, and log every call to
ML.AGENT_RUNS under the current run. Results are small JSON-ready dicts whose IDs are already in
citation form (C- complaint, R- recall, T- bulletin, I- investigation), so the verifier can check
whatever the agent cites.

    TOOL_SPECS   JSON schemas in the OpenAI / Groq "tools" format, for LLM tool calling
    call_tool    run a tool by name with an argument dict (what the agent loop uses)
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable

import numpy as np

from vroomcheck.agents import runlog

log = logging.getLogger(__name__)

MAX_ROWS = 20
TEXT_CHARS = 300          # snippet length returned to the LLM, to keep tokens low
MIN_TSB_SIMILARITY = 0.30  # below this a bulletin is about something else; say so instead of returning it
# A vehicle's own recalls get a lower bar and a longer list: owners describe symptoms ("stalls") while a recall
# often names the internal cause ("connecting rod bearings"), so the matching recall can score 0.25-0.30 and rank
# 4th-7th. In the evaluation this hid the actual recall for 3 of 8 recalled alerts; at 0.25 and 10 candidates the
# same searches return all 8, and the 5 already found stay at rank 1.
VEHICLE_RECALL_MIN_SIMILARITY = 0.25
VEHICLE_RECALL_CANDIDATES = 10


class ToolError(ValueError):
    """Bad input from the agent; the message is sent back to the LLM so it can correct the call."""


# ---------------------------------------------------------------- input checks
def _name(v: Any, field: str, required: bool = True) -> str | None:
    if v is None or str(v).strip() == "":
        if required:
            raise ToolError(f"{field} is required")
        return None
    v = str(v).strip().upper()
    if len(v) > 60:
        raise ToolError(f"{field} is too long")
    return v


def _year(v: Any, field: str, required: bool = False) -> int | None:
    if v is None or v == "":
        if required:
            raise ToolError(f"{field} is required")
        return None
    try:
        y = int(v)
    except (TypeError, ValueError):
        raise ToolError(f"{field} must be a year like 2021") from None
    if not 1990 <= y <= 2030:
        raise ToolError(f"{field} must be between 1990 and 2030")
    return y


def _k(v: Any, default: int) -> int:
    try:
        return max(1, min(int(v if v is not None else default), MAX_ROWS))
    except (TypeError, ValueError):
        raise ToolError("k must be a whole number") from None


def _cluster(v: Any) -> str:
    v = _name(v, "cluster_id")
    if "__" not in v:
        raise ToolError("cluster_id looks like MAKE__MODEL__NNN, e.g. TOYOTA__TACOMA__001")
    return v


def _snip(t: Any, n: int = TEXT_CHARS) -> str:
    t = "" if t is None else " ".join(str(t).split())
    return t if len(t) <= n else t[:n] + "..."


def _con():
    from vroomcheck.db import agent_connection

    return agent_connection()


def _rows(sql: str, params: list | None = None) -> list[dict]:
    df = _con().execute(sql, params or []).df()
    return df.to_dict("records")


def _iso(v: Any) -> str | None:
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)[:10]


# ---------------------------------------------------------------- tools
def search_complaints(query: str, make: str | None = None, model: str | None = None,
                      model_year: int | None = None, k: int = 8) -> dict:
    """Owner complaints closest in meaning to a description (Pinecone semantic search)."""
    from vroomcheck.detection.embed import embed_texts
    from vroomcheck.services import vector_store

    if not query or len(str(query).strip()) < 3:
        raise ToolError("query must describe the failure in a few words")
    f = {"make": _name(make, "make", False), "model": _name(model, "model", False),
         "model_year": _year(model_year, "model_year")}
    hits = vector_store.search("complaints", embed_texts([str(query).lower()[:500]])[0], k=_k(k, 8), filter=f)
    if not hits:
        return {"complaints": [], "note": "no matching complaints"}
    ids = [h[0] for h in hits]
    rows = {r["odino"]: r for r in _rows(f"""
        select c.odino, c.make, c.model, c.model_year, c.received_date, c.primary_component,
               c.is_crash, c.is_fire, c.injured, c.deaths, c.miles, c.narrative, m.cluster_id
        from marts.fct_complaints c left join ml.cluster_members m using (odino)
        where c.odino in ({",".join("?" * len(ids))})""", ids)}
    out = []
    for odino, score in hits:
        r = rows.get(odino)
        if r:
            out.append({"id": f"C-{odino}", "similarity": round(score, 3),
                        "vehicle": f"{r['model_year']} {r['make']} {r['model']}",
                        "received": _iso(r["received_date"]), "component": r["primary_component"],
                        "crash": bool(r["is_crash"]), "fire": bool(r["is_fire"]),
                        "injured": int(r["injured"] or 0), "deaths": int(r["deaths"] or 0),
                        "miles": None if r["miles"] is None or np.isnan(r["miles"]) else int(r["miles"]),
                        "cluster_id": r["cluster_id"] if isinstance(r["cluster_id"], str) else None,
                        "text": _snip(r["narrative"])})
    return {"complaints": out}


def similar_recalls(description: str | None = None, cluster_id: str | None = None,
                    make: str | None = None, k: int = 5) -> dict:
    """Past passenger-vehicle recalls most similar to a defect (from any manufacturer unless make is set).
    Give either a text description or a cluster_id (uses the cluster's average complaint)."""
    from vroomcheck.detection.embed import embed_texts
    from vroomcheck.services import vector_store

    if cluster_id:
        cid = _cluster(cluster_id)
        v = _con().execute("select centroid::array from ml.clusters where cluster_id = ?", [cid]).fetchone()
        if not v:
            raise ToolError(f"unknown cluster_id {cid}")
        vec = np.asarray(json.loads(v[0]) if isinstance(v[0], str) else v[0], dtype=np.float32)
    elif description and len(str(description).strip()) >= 3:
        vec = embed_texts([str(description).lower()[:500]])[0]
    else:
        raise ToolError("give a description of the defect or a cluster_id")
    hits = vector_store.search("recalls", vec, k=_k(k, 5), filter={"make": _name(make, "make", False)})
    if not hits:
        return {"recalls": [], "note": "no similar recalls"}
    ids = [h[0] for h in hits]
    rows = {r["campno"]: r for r in _rows(f"""
        select campno, recall_date, makes, component_tops, potentially_affected,
               defect_summary, consequence_summary
        from marts.fct_recalls where campno in ({",".join("?" * len(ids))})""", ids)}
    from vroomcheck.detection.text import strip_recall_intro

    return {"recalls": [
        {"id": f"R-{c}", "similarity": round(s, 3), "date": _iso(rows[c]["recall_date"]),
         "makes": rows[c]["makes"], "component": rows[c]["component_tops"],
         "vehicles_affected": None if rows[c]["potentially_affected"] is None
         or np.isnan(rows[c]["potentially_affected"]) else int(rows[c]["potentially_affected"]),
         "defect": _snip(strip_recall_intro(rows[c]["defect_summary"])),
         "consequence": _snip(rows[c]["consequence_summary"], 200)}
        for c, s in hits if c in rows]}


def p_score_history(make: str, model: str, component: str | None = None, months: int = 24) -> dict:
    """The ESV26-289 fleet-comparison indicator per month: P in (-1, 1), how far this vehicle's share
    of complaints for a component is above the rest of the fleet, and whether the 6-month test flags it.
    Without a component, returns the components most elevated in the latest month."""
    mk, md = _name(make, "make"), _name(model, "model")
    months = max(1, min(int(months or 24), 60))
    comp = _name(component, "component", False)
    if comp:
        rows = _rows(f"""select month, n, n_12m, share, baseline, p_indicator, is_elevated
                         from ml.vehicle_component_indicator
                         where make = ? and model = ? and component = ?
                         order by month desc limit {months}""", [mk, md, comp])
        events = _rows("""select start_month, end_month, flagged_months, peak_p_indicator, event_complaints
                          from ml.indicator_events where make = ? and model = ? and component = ?
                          order by start_month desc limit 5""", [mk, md, comp])
        if not rows:
            raise ToolError(f"no indicator for {mk} {md} {comp}; call without component to list components")
        return {"vehicle": f"{mk} {md}", "component": comp,
                "months": [{"month": _iso(r["month"]), "complaints": int(r["n"]),
                            "share": round(float(r["share"]), 3), "fleet_share": round(float(r["baseline"]), 3),
                            "p": round(float(r["p_indicator"]), 3), "flagged": bool(r["is_elevated"])}
                           for r in reversed(rows)],
                "events": [{"start": _iso(e["start_month"]), "end": _iso(e["end_month"]),
                            "flagged_months": int(e["flagged_months"]), "peak_p": round(float(e["peak_p_indicator"]), 3),
                            "complaints": int(e["event_complaints"])} for e in events]}
    rows = _rows("""select component, n_12m, share, baseline, p_indicator, is_elevated
                    from ml.vehicle_component_indicator
                    where make = ? and model = ?
                    qualify month = max(month) over ()
                    order by p_indicator desc limit 10""", [mk, md])
    if not rows:
        raise ToolError(f"no indicator rows for {mk} {md}; check the make and model spelling")
    return {"vehicle": f"{mk} {md}", "latest_month_components": [
        {"component": r["component"], "complaints_12m": int(r["n_12m"]), "share": round(float(r["share"]), 3),
         "fleet_share": round(float(r["baseline"]), 3), "p": round(float(r["p_indicator"]), 3),
         "flagged": bool(r["is_elevated"])} for r in rows]}


def affected_model_years(cluster_id: str) -> dict:
    """Model years a defect cluster is concentrated in (ESV26-289 binomial test, Bonferroni-corrected)."""
    cid = _cluster(cluster_id)
    rows = _rows("""select model_year, n, expected, p_value, is_elevated from ml.cluster_model_years
                    where cluster_id = ? order by model_year""", [cid])
    if not rows:
        raise ToolError(f"unknown cluster_id {cid}")
    years = [{"model_year": int(r["model_year"]), "complaints": int(r["n"]),
              "expected_if_even": round(float(r["expected"]), 1), "p_value": float(f"{r['p_value']:.3g}"),
              "elevated": bool(r["is_elevated"])} for r in rows]
    flagged = [y["model_year"] for y in years if y["elevated"]]
    return {"cluster_id": cid, "elevated_years": flagged, "years": years,
            "note": None if flagged else "no single year stands out; complaints are spread across the span"}


def related_tsbs(make: str, model: str, year_from: int, year_to: int, query: str | None = None,
                 component: str | None = None, k: int = 5) -> dict:
    """Manufacturer service bulletins (TSBs) for a vehicle and model-year range, optionally ranked by
    how closely their summary matches a defect description."""
    mk, md = _name(make, "make"), _name(model, "model")
    y0, y1 = _year(year_from, "year_from", True), _year(year_to, "year_to", True)
    if y0 > y1:
        y0, y1 = y1, y0
    comp = _name(component, "component", False)
    rows = _rows("""select distinct t.nhtsa_id, t.tsb_document_id, t.communication_date, t.component_tops, t.summary
                    from marts.bridge_tsb_vehicle b join marts.fct_tsbs t using (nhtsa_id)
                    where b.make = ? and b.model = ? and b.model_year between ? and ?
                      and (? is null or b.component_top = ?)
                      and t.communication_type not ilike '%emission%'
                      and t.summary not ilike 'OBSOLETE NOTICE%'      -- superseded bulletins
                    order by t.communication_date desc limit 150""", [mk, md, y0, y1, comp, comp])
    if not rows:
        return {"bulletins": [], "note": f"no bulletins for {y0}-{y1} {mk} {md}"}
    if query:
        from vroomcheck.detection.embed import embed_texts

        q = embed_texts([str(query).lower()[:500]])[0]
        sims = embed_texts([str(r["summary"]).lower()[:800] for r in rows]) @ q
        for r, s in zip(rows, sims):
            r["similarity"] = round(float(s), 3)
        rows.sort(key=lambda r: r["similarity"], reverse=True)
        close = [r for r in rows if r["similarity"] >= MIN_TSB_SIMILARITY]
        if not close:
            return {"bulletins": [], "note": f"no bulletin for {y0}-{y1} {mk} {md} closely matches this defect "
                                             f"({len(rows)} bulletins checked, best similarity {rows[0]['similarity']})"}
        rows = close
    return {"bulletins": [{"id": f"T-{r['nhtsa_id']}", "document": r["tsb_document_id"],
                           "date": _iso(r["communication_date"]), "component": r["component_tops"],
                           **({"similarity": r["similarity"]} if "similarity" in r else {}),
                           "text": _snip(r["summary"])} for r in rows[:_k(k, 5)]]}


def vehicle_recalls(make: str, model: str, year_from: int, year_to: int, query: str | None = None,
                    component: str | None = None, k: int = VEHICLE_RECALL_CANDIDATES) -> dict:
    """Recalls already issued for this vehicle and model-year range, ranked by how closely their defect and
    consequence match a description of the failure (up to 10 candidates). Shows whether the failure is already
    covered by a recall, with each recall's date, the model years it covers and its consequence. The best match
    by wording is not always the right one: compare each candidate's consequence with the symptoms owners report."""
    mk, md = _name(make, "make"), _name(model, "model")
    y0, y1 = _year(year_from, "year_from", True), _year(year_to, "year_to", True)
    if y0 > y1:
        y0, y1 = y1, y0
    comp = _name(component, "component", False)
    # No component filter: recalls file the same failure under other component names (an ENGINE complaint's
    # recall can sit under POWER TRAIN), and a filter made the evaluation report "no recalls" for two vehicles
    # that had the matching one. A matching component only nudges the ranking.
    rows = _rows("""select r.campno, r.recall_date, r.component_tops, r.potentially_affected,
                           r.defect_summary, r.consequence_summary,
                           array_agg(distinct b.model_year) within group (order by b.model_year) as years
                    from marts.bridge_recall_vehicle b join marts.fct_recalls r using (campno)
                    where b.make = ? and b.model = ? and b.model_year between ? and ?
                    group by all order by r.recall_date desc limit 200""", [mk, md, y0, y1])
    if not rows:
        return {"recalls": [], "note": f"no recalls on record for {y0}-{y1} {mk} {md}"}
    from vroomcheck.detection.text import strip_recall_intro

    for r in rows:
        r["defect"] = strip_recall_intro(r["defect_summary"])
    if query:
        from vroomcheck.detection.embed import embed_texts

        qv = embed_texts([str(query).lower()[:500]])[0]
        # defect AND consequence: owners describe symptoms ("stalls, overheats"), a recall's defect often the
        # cause ("piston oil rings"); its consequence text describes the symptoms
        sims = embed_texts([f"{r['defect']} {r['consequence_summary'] or ''}".lower()[:900] for r in rows]) @ qv
        for r, s in zip(rows, sims):
            bonus = 0.05 if comp and comp in str(r["component_tops"] or "") else 0.0
            r["similarity"] = round(float(s) + bonus, 3)
        rows.sort(key=lambda r: r["similarity"], reverse=True)
        close = [r for r in rows if r["similarity"] >= VEHICLE_RECALL_MIN_SIMILARITY]
        if not close:
            return {"recalls": [], "note": f"none of the {len(rows)} recalls for {y0}-{y1} {mk} {md} closely matches "
                                           f"this failure (best similarity {rows[0]['similarity']}): no recall covers it yet"}
        rows = close

    def years(v):
        return json.loads(v) if isinstance(v, str) else list(v or [])

    return {"recalls": [{"id": f"R-{r['campno']}", **({"similarity": r["similarity"]} if "similarity" in r else {}),
                         "date": _iso(r["recall_date"]), "makes": mk, "models": md, "component": r["component_tops"],
                         "model_years": years(r["years"]),
                         "vehicles_affected": None if r["potentially_affected"] is None
                         or np.isnan(r["potentially_affected"]) else int(r["potentially_affected"]),
                         "defect": _snip(r["defect"]), "consequence": _snip(r["consequence_summary"], 200)}
                        for r in rows[:_k(k, VEHICLE_RECALL_CANDIDATES)]]}


def related_investigations(make: str, model: str, year_from: int, year_to: int, k: int = 5) -> dict:
    """NHTSA defect investigations covering a vehicle and model-year range, newest first, with any
    recall they led to."""
    mk, md = _name(make, "make"), _name(model, "model")
    y0, y1 = _year(year_from, "year_from", True), _year(year_to, "year_to", True)
    if y0 > y1:
        y0, y1 = y1, y0
    rows = _rows(f"""select distinct i.action_number, i.investigation_type, i.opened_date, i.closed_date,
                            i.campno, i.component_tops, i.subject, i.summary
                     from marts.bridge_investigation_vehicle b join marts.fct_investigations i using (action_number)
                     where b.make = ? and b.model = ? and b.model_year between ? and ?
                     order by i.opened_date desc limit {_k(k, 5)}""", [mk, md, y0, y1])
    return {"investigations": [{"id": f"I-{r['action_number']}", "type": r["investigation_type"],
                                "opened": _iso(r["opened_date"]), "closed": _iso(r["closed_date"]),
                                "led_to_recall": f"R-{r['campno']}" if isinstance(r["campno"], str) else None,
                                "component": r["component_tops"], "subject": _snip(r["subject"], 150),
                                "text": _snip(r["summary"])} for r in rows],
            **({} if rows else {"note": f"no investigations for {y0}-{y1} {mk} {md}"})}


def harm_counts(cluster_id: str | None = None, make: str | None = None, model: str | None = None,
                model_year: int | None = None, component: str | None = None) -> dict:
    """Crashes, fires, injuries and deaths reported in complaints, for a defect cluster or for a
    vehicle (make + model, optional model year and component). Includes example complaint IDs."""
    if cluster_id:
        cid = _cluster(cluster_id)
        src = "ml.cluster_members m join marts.fct_complaints c using (odino) where m.cluster_id = ?"
        params: list = [cid]
        label = cid
    else:
        mk, md = _name(make, "make"), _name(model, "model")
        y, comp = _year(model_year, "model_year"), _name(component, "component", False)
        src = "marts.fct_complaints c where c.make = ? and c.model = ?"
        params = [mk, md]
        if y:
            src += " and c.model_year = ?"; params.append(y)
        if comp:
            src += " and c.primary_component = ?"; params.append(comp)
        label = " ".join(str(x) for x in (y, mk, md, comp) if x)
    r = _rows(f"""select count(*) as complaints, count_if(c.is_crash) as crashes, count_if(c.is_fire) as fires,
                         sum(c.injured) as injured, sum(c.deaths) as deaths,
                         array_slice(array_agg(case when c.is_crash or c.is_fire or c.injured > 0 or c.deaths > 0
                                                    then c.odino end)
                                     within group (order by c.harm_score desc), 0, 5) as examples
                  from {src}""", params)[0]
    if not r["complaints"]:
        raise ToolError(f"no complaints for {label}")
    ex = json.loads(r["examples"]) if isinstance(r["examples"], str) else (r["examples"] or [])
    return {"scope": label, "complaints": int(r["complaints"]), "crashes": int(r["crashes"]),
            "fires": int(r["fires"]), "injured": int(r["injured"] or 0), "deaths": int(r["deaths"] or 0),
            "example_ids": [f"C-{x}" for x in ex]}


# ---------------------------------------------------------------- registry + dispatch
TOOLS: dict[str, Callable[..., dict]] = {f.__name__: f for f in (
    search_complaints, similar_recalls, vehicle_recalls, p_score_history, affected_model_years,
    related_tsbs, related_investigations, harm_counts)}

_S = {"type": "string"}
_I = {"type": "integer"}
TOOL_SPECS = [
    {"type": "function", "function": {"name": "search_complaints", "description": search_complaints.__doc__.strip(),
     "parameters": {"type": "object", "required": ["query"], "properties": {
         "query": {**_S, "description": "failure described in plain words"}, "make": _S, "model": _S,
         "model_year": _I, "k": {**_I, "description": "results, max 20"}}}}},
    {"type": "function", "function": {"name": "similar_recalls", "description": similar_recalls.__doc__.strip(),
     "parameters": {"type": "object", "properties": {
         "description": _S, "cluster_id": _S, "make": {**_S, "description": "only this manufacturer"},
         "k": _I}}}},
    {"type": "function", "function": {"name": "p_score_history", "description": p_score_history.__doc__.strip(),
     "parameters": {"type": "object", "required": ["make", "model"], "properties": {
         "make": _S, "model": _S, "component": {**_S, "description": "e.g. STEERING; omit to list components"},
         "months": _I}}}},
    {"type": "function", "function": {"name": "affected_model_years", "description": affected_model_years.__doc__.strip(),
     "parameters": {"type": "object", "required": ["cluster_id"], "properties": {"cluster_id": _S}}}},
    {"type": "function", "function": {"name": "related_tsbs", "description": related_tsbs.__doc__.strip(),
     "parameters": {"type": "object", "required": ["make", "model", "year_from", "year_to"], "properties": {
         "make": _S, "model": _S, "year_from": _I, "year_to": _I,
         "query": {**_S, "description": "defect description to rank bulletins by"}, "component": _S, "k": _I}}}},
    {"type": "function", "function": {"name": "vehicle_recalls", "description": vehicle_recalls.__doc__.strip(),
     "parameters": {"type": "object", "required": ["make", "model", "year_from", "year_to"], "properties": {
         "make": _S, "model": _S, "year_from": _I, "year_to": _I,
         "query": {**_S, "description": "the failure described in plain words, to rank the recalls by"},
         "component": _S, "k": _I}}}},
    {"type": "function", "function": {"name": "related_investigations", "description": related_investigations.__doc__.strip(),
     "parameters": {"type": "object", "required": ["make", "model", "year_from", "year_to"], "properties": {
         "make": _S, "model": _S, "year_from": _I, "year_to": _I, "k": _I}}}},
    {"type": "function", "function": {"name": "harm_counts", "description": harm_counts.__doc__.strip(),
     "parameters": {"type": "object", "properties": {
         "cluster_id": _S, "make": _S, "model": _S, "model_year": _I, "component": _S}}}},
]


def call_tool(name: str, args: dict | None = None) -> dict:
    """Run a tool by name. Bad input returns {"error": ...} so the agent can retry; every call is logged."""
    args = dict(args or {})
    if name not in TOOLS:
        return {"error": f"unknown tool {name}; available: {', '.join(TOOLS)}"}
    run_id = runlog.CURRENT_RUN.get()
    t0 = time.perf_counter()
    try:
        out = TOOLS[name](**args)
        status, err = "ok", None
    except ToolError as e:
        out, status, err = {"error": str(e)}, "bad_input", str(e)
    except TypeError as e:                    # unexpected or missing argument names
        out, status, err = {"error": f"invalid arguments: {e}"}, "bad_input", str(e)
    except Exception as e:
        log.exception("tool %s failed", name)
        out, status, err = {"error": f"{name} failed: {type(e).__name__}"}, "error", repr(e)
    if run_id:
        n = sum(len(v) for v in out.values() if isinstance(v, list))
        runlog.log_step(run_id, "tool", tool=name, input=args, seconds=time.perf_counter() - t0,
                        output_summary=err or f"{n} items", status=status, error=err)
    return out
