"""Read-only data: the dashboard's pages (overview, vehicles, alerts, VIN check, search, proof).

No LLM calls here. The heavier page builders are cached on the server for 10-30 minutes
(vroomcheck/services/ui_data.py), so repeated page views do not wake the Snowflake warehouse.
"""
from __future__ import annotations

import json
import re
from enum import Enum
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi import Path as PathParam

from api.backend import call
from api.security import require_api_key
from vroomcheck.services import queries as q
from vroomcheck.services import ui_data as ui

router = APIRouter(tags=["data"], dependencies=[Depends(require_api_key)])
APP_DIR = Path(__file__).resolve().parents[2] / "app"
VIN = re.compile(r"[A-HJ-NPR-Z0-9]{17}")


class AlertStatus(str, Enum):
    EMERGING = "EMERGING"
    RECALLED = "RECALLED"
    WATCH = "WATCH"
    NON_DEFECT = "NON-DEFECT"
    ALL = "ALL"


def _found(value, what: str):
    if not value:
        raise HTTPException(404, f"No {what} found.")
    return value


@router.get("/overview", summary="Home page numbers: alert counts, data freshness, back-test, top emerging alerts")
def overview():
    return call(ui.overview)


@router.get("/vehicles", summary="Every vehicle line in scope, with complaint, harm, recall and alert counts")
def vehicles():
    return call(ui.vehicles)


@router.get("/vehicles/{make}/{model}", summary="One vehicle line: totals, trends, components, recalls, alerts")
def vehicle(make: str = PathParam(max_length=60), model: str = PathParam(max_length=80)):
    return _found(call(ui.vehicle, make, model), f"vehicle {make} {model}")


@router.get("/alerts", summary="Complaint patterns by status, highest priority first")
def alerts(status: AlertStatus = AlertStatus.EMERGING, make: str | None = Query(None, max_length=60),
           limit: int = Query(50, ge=1, le=500)):
    return call(q.list_alerts, None if status == AlertStatus.ALL else status.value, make.upper() if make else None, limit)


@router.get("/clusters/{cluster_id}", summary="One complaint pattern: monthly counts, typical complaints, its brief")
def cluster(cluster_id: str = PathParam(max_length=120)):
    return _found(call(ui.cluster, cluster_id), f"alert {cluster_id}")


@router.get("/clusters/{cluster_id}/similar-recalls", summary="Past recalls (any maker) most like this pattern")
def similar_recalls(cluster_id: str = PathParam(max_length=120), k: int = Query(5, ge=1, le=20)):
    _found(call(q.get_cluster, cluster_id), f"alert {cluster_id}")
    return call(lambda: q.similar_recalls(q.cluster_centroid(cluster_id), k=k))


@router.get("/proof", summary="Back-test: how early past recalls would have been flagged")
def proof():
    return call(ui.proof)


@router.get("/backtest/summary", summary="Back-test headline numbers")
def backtest_summary():
    return call(q.backtest_summary)


@router.get("/vin/{vin}", summary="Decode a VIN, its official recalls and complaint patterns with no recall")
def vin_check(vin: str):
    vin = vin.strip().upper()
    if not VIN.fullmatch(vin):
        raise HTTPException(422, "A VIN has 17 letters and digits (no I, O or Q).")
    r = call(q.vin_check, vin)
    if isinstance(r, dict) and r.get("error"):      # NHTSA could not decode it: keep what it said
        raise HTTPException(404, {"error": r["error"], "vehicle": r.get("vehicle") or {}})
    return r


@router.get("/search", summary="Find owner complaints that describe the same failure, by meaning")
def search(q_: str = Query(..., alias="q", min_length=3, max_length=500, description="The problem in plain words"),
           make: str | None = Query(None, max_length=60), model: str | None = Query(None, max_length=80),
           k: int = Query(10, ge=1, le=50)):
    return call(q.search_complaints, q_, make.upper() if make else None, model.upper() if model else None, k)


@router.get("/evaluation", summary="The last agent evaluation (app/eval_results.json)")
def evaluation():
    try:
        return json.loads((APP_DIR / "eval_results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(404, "No evaluation yet: run python scripts/evaluate_agents.py.")
