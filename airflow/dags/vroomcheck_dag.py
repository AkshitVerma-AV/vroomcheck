"""Daily Vroomcheck pipeline.

NHTSA republishes its flat files every day, so the DAG runs daily:

    download -> load_raw -> quality_gate -> dbt -> paper_indicator -> embed -> cluster -> pinecone
             -> model_years -> detect -> backtest -> supervise

* download only fetches files NHTSA has changed (ETag manifest), then everything is rebuilt on Snowflake.
* cluster keeps each cluster's ID from the previous run (vroomcheck.detection.cluster.stable_ids), so
  re-clustering never renumbers alerts and existing briefs and reviews keep pointing at the same failure.
* pinecone copies the new complaint and recall vectors into the index.
* supervise does nothing by default: the agents run only when a person asks (the dashboard's Run or
  Supervisor button). With VC_AUTO_SUPERVISE=1 (airflow/.env) it runs the Supervisor: it ranks the alerts,
  skips those with a recent brief, investigates at most VC_SUPERVISOR_DAILY_INVESTIGATIONS a day, and every
  new brief waits in the Review queue. In Docker it uses the free models unless OpenAI is enabled
  (see airflow/docker-compose.yml).

Every task is one step of scripts/run_pipeline.py, run with the project's own virtualenv, so the DAG
and a local run (`python scripts/run_pipeline.py`) always do the same thing.
The project is mounted at /opt/vroomcheck (see airflow/docker-compose.yml).
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT = "/opt/vroomcheck"
PYTHON = "/home/airflow/vc-venv/bin/python"

# task id -> run_pipeline.py step
TASKS = [("download_nhtsa", "download"), ("load_raw", "load"), ("quality_gate", "dq"), ("dbt", "dbt"),
         ("paper_indicator", "indicator"), ("embed", "embed"), ("cluster", "cluster"), ("pinecone", "pinecone"),
         ("model_years", "model_years"), ("detect", "detect"), ("backtest", "backtest"), ("supervise", "supervise")]

default_args = {"owner": "vroomcheck", "retries": 2, "retry_delay": timedelta(minutes=10)}

with DAG(
    dag_id="vroomcheck_daily",
    description="NHTSA complaints -> warehouse -> defect clusters -> cited early warnings for review",
    start_date=datetime(2026, 12, 1),
    schedule="0 6 * * *",          # 06:00 UTC: NHTSA files refresh overnight
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["vroomcheck", "nhtsa"],
) as dag:
    previous = None
    for task_id, step in TASKS:
        task = BashOperator(
            task_id=task_id,
            bash_command=f"cd {PROJECT} && {PYTHON} scripts/run_pipeline.py --only {step} --scheduled",
            # the agents' LLM calls are the only paid or rate-limited step: don't retry them blindly
            retries=0 if step == "supervise" else default_args["retries"],
            execution_timeout=timedelta(hours=2),
        )
        if previous is not None:
            previous >> task
        previous = task
