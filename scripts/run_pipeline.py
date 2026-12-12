"""Run the full Vroomcheck pipeline locally. The Airflow DAG (airflow/dags/vroomcheck_dag.py) runs
these same steps, one task each, in this order.

    python scripts/run_pipeline.py                 # everything
    python scripts/run_pipeline.py --from embed    # resume from a step
    python scripts/run_pipeline.py --only dbt
    python scripts/run_pipeline.py --only supervise   # let the Supervisor investigate now (spends LLM credit)

The agents never run on their own: a full run, or the Airflow DAG (--scheduled), skips the supervise step
unless VC_AUTO_SUPERVISE=1. Asking for it by name (--only supervise) runs it.
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vroomcheck import config  # noqa: E402

log = logging.getLogger("pipeline")


def dbt(*args: str) -> None:
    exe = Path(sys.executable).with_name("dbt.exe" if sys.platform == "win32" else "dbt")
    cmd = [str(exe), *args, "--target", config.DBT_TARGET,
           "--project-dir", str(config.DBT_DIR), "--profiles-dir", str(config.DBT_DIR)]
    log.info("$ %s", " ".join(cmd[:2] + list(args)))
    subprocess.run(cmd, check=True, cwd=config.DBT_DIR)


def step_download():
    from vroomcheck.ingestion.download import download_all
    download_all()


def step_load():
    if config.BACKEND == "snowflake":
        # PUT + COPY INTO RAW; the 19-check gate runs as its own step (dq) right after
        from vroomcheck.ingestion.load_raw_snowflake import load_all
        load_all(run_gate=False)
    else:
        from vroomcheck.ingestion.load_raw import load_all
        load_all()


def step_dq():
    """The 19-check data-quality gate: raises, and so stops the pipeline, if a critical check fails."""
    from vroomcheck.ingestion.quality_checks import run_checks
    run_checks(True, "snowflake" if config.BACKEND == "snowflake" else "duckdb")


def step_dbt():
    dbt("seed")
    dbt("run")
    dbt("test")


def step_indicator():
    from vroomcheck.detection.indicator import run_indicator
    run_indicator()


def step_embed():
    from vroomcheck.detection.embed import embed_complaints, embed_recalls
    embed_recalls()
    embed_complaints()


def step_cluster():
    from vroomcheck.detection.cluster import run_clustering
    run_clustering()


def step_pinecone():
    """Copy new embeddings into the Pinecone index (after clustering, so cluster ids are in the metadata)."""
    if not config.PINECONE_API_KEY:
        log.info("PINECONE_API_KEY not set; skipping (vector search uses Snowflake)")
        return
    sys.path.insert(0, str(ROOT / "scripts"))
    from sync_pinecone import sync
    log.info("pinecone sync: %s", sync())


def step_model_years():
    from vroomcheck.detection.model_years import run_model_years
    run_model_years()


def step_detect():
    from vroomcheck.detection.spike import build_alerts, match_recalls, run_spike_detection
    run_spike_detection()
    match_recalls()
    build_alerts()


def step_backtest():
    from vroomcheck.detection.backtest import run_backtest
    run_backtest()


def step_supervise(asked: bool = False):
    """The Supervisor ranks the alerts and investigates the top ones; the briefs wait in the Review queue.
    It skips alerts with a recent brief and stops at the daily cap, so a re-run the same day is cheap.
    Only when a person asks for it (--only supervise) or VC_AUTO_SUPERVISE=1 allows it on a schedule."""
    if not (asked or config.AUTO_SUPERVISE):
        log.info("supervise skipped: the agents run only when someone asks (the dashboard's Run or Supervisor "
                 "button, or --only supervise); set VC_AUTO_SUPERVISE=1 to run it on a schedule")
        return
    from vroomcheck.agents.supervisor import supervise
    report = supervise()
    log.info("supervisor run %s: picked %s%s", report["run_id"], [p["cluster_id"] for p in report["picks"]] or "nothing",
             f" ({report['cap_note']})" if report.get("cap_note") else "")
    for r in report.get("results", []):
        log.info("  %s: %s", r.get("cluster_id"), r.get("status"))


STEPS = [("download", step_download), ("load", step_load), ("dq", step_dq), ("dbt", step_dbt),
         ("indicator", step_indicator), ("embed", step_embed), ("cluster", step_cluster),
         ("pinecone", step_pinecone), ("model_years", step_model_years), ("detect", step_detect),
         ("backtest", step_backtest), ("supervise", step_supervise)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=[s for s, _ in STEPS])
    ap.add_argument("--only", choices=[s for s, _ in STEPS])
    ap.add_argument("--scheduled", action="store_true",
                    help="started by a scheduler (Airflow): the supervise step runs only with VC_AUTO_SUPERVISE=1")
    a = ap.parse_args()
    names = [s for s, _ in STEPS]
    todo = STEPS
    if a.only:
        todo = [s for s in STEPS if s[0] == a.only]
    elif a.start:
        todo = STEPS[names.index(a.start):]
    for name, fn in todo:
        t = time.time()
        log.info("=== %s ===", name)
        if name == "supervise":
            fn(asked=a.only == "supervise" and not a.scheduled)
        else:
            fn()
        log.info("=== %s done in %.1fs ===", name, time.time() - t)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    main()
