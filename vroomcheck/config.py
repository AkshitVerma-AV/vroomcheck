"""Central configuration for Vroomcheck.

Everything that differs between a laptop demo and a production deployment
(warehouse location, LLM provider, scope filters) lives here and can be
overridden with environment variables or a .env file.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# ---------------------------------------------------------------- storage
# snowflake: the pipeline, ML layer and apps read and write Snowflake (database VROOMCHECK).
# duckdb: the local file below, now only the dbt dev target and the source of the ML move.
BACKEND = os.getenv("VC_BACKEND", "snowflake")
DBT_TARGET = os.getenv("VC_DBT_TARGET", "snowflake" if BACKEND == "snowflake" else "dev")
LANDING_DIR = Path(os.getenv("VC_LANDING_DIR", ROOT / "data" / "landing"))
WAREHOUSE_PATH = Path(os.getenv("VC_WAREHOUSE", ROOT / "warehouse" / "vroomcheck.duckdb"))
DBT_DIR = ROOT / "dbt" / "vroomcheck"

# ---------------------------------------------------------------- scope
# Pitch scope: passenger vehicles, model years 2015+, no tires / child seats / equipment.
MIN_MODEL_YEAR = int(os.getenv("VC_MIN_MODEL_YEAR", "2015"))
MIN_RECEIVED_YEAR = int(os.getenv("VC_MIN_RECEIVED_YEAR", "2015"))

# ---------------------------------------------------------------- detection
EMBED_MODEL = os.getenv("VC_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_DIM = 384
EMBED_BATCH = int(os.getenv("VC_EMBED_BATCH", "256"))
# torch: sentence-transformers. onnx: the same MiniLM weights exported to ONNX and run with ONNX Runtime, no torch
# (identical vectors, about 400 MB less memory: the API on a 512 MB free host). auto: torch when installed, else onnx.
EMBED_ENGINE = os.getenv("VC_EMBED_ENGINE", "auto").strip().lower()
# The ONNX export of EMBED_MODEL (must be the same model, or the query vectors will not match the stored ones)
EMBED_ONNX_REPO = os.getenv("VC_EMBED_ONNX_REPO", "Qdrant/all-MiniLM-L6-v2-onnx")
EMBED_ONNX_CACHE = os.getenv("VC_EMBED_CACHE") or None      # where the ONNX model is downloaded (default: HF cache)
# Texts per ONNX run: its working memory grows with the batch (150 bulletin summaries at once ran a 512 MB
# instance out of memory; batches of 8 peak about 140 MB lower than 16)
EMBED_ONNX_BATCH = int(os.getenv("VC_EMBED_ONNX_BATCH", "8"))
MAX_TOKENS = 256                                             # MiniLM's limit, as in sentence-transformers
# Only vehicle models with at least this many complaints get their own clustering run.
MIN_COMPLAINTS_PER_MODEL = int(os.getenv("VC_MIN_COMPLAINTS_PER_MODEL", "150"))
# Optional comma-separated make filter to keep a demo run small, e.g. "FORD,TESLA,KIA".
FOCUS_MAKES = [m.strip().upper() for m in os.getenv("VC_FOCUS_MAKES", "").split(",") if m.strip()]
HDBSCAN_MIN_CLUSTER = int(os.getenv("VC_HDBSCAN_MIN_CLUSTER", "15"))
RECALL_MATCH_THRESHOLD = float(os.getenv("VC_RECALL_MATCH_THRESHOLD", "0.65"))

# Which signal raises an alert:
#   poisson  - the cluster's own causal Poisson spike test (the original detector)
#   paper    - the fleet-normalised indicator from ESV26-289 (detection/indicator.py)
#   combined - both must fire; either - at least one fires
DETECTOR = os.getenv("VC_DETECTOR", "poisson")

# ESV26-289 settings ("A Check Engine Light for the Automotive Industry", Jones et al.),
# with the paper's daily windows converted to months.
PAPER_COUNT_MONTHS = 12            # trailing window for complaint counts (paper: one year)
PAPER_TEST_MONTHS = 6              # rolling hypothesis-test window (paper: 180 days)
PAPER_THRESHOLD = 0.65             # H1: mean of 0.5 * (P + 1) over the window > 0.65
PAPER_CONFIDENCE = 0.99            # flag when 1 - p >= 0.99
PAPER_MERGE_GAP_MONTHS = 12        # flags less than 365 days apart form one event
PAPER_MIN_SUPPORT = 3              # minimum trailing-year complaints behind a flag
PAPER_MODEL_YEAR_ALPHA = 0.05      # binomial test for affected model years (Bonferroni)

# ---------------------------------------------------------------- LLM
LLM_PROVIDER = os.getenv("VC_LLM_PROVIDER", "groq")  # groq | gemini | offline
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# Groq shut down Llama 3.3 70B on 16 Aug 2026; gpt-oss-120b is its recommended replacement.
GROQ_MODEL = os.getenv("VC_GROQ_MODEL", "openai/gpt-oss-120b")          # planning and drafting
GROQ_FAST_MODEL = os.getenv("VC_GROQ_FAST_MODEL", "openai/gpt-oss-20b")  # checking (verifier); own rate-limit quota
REASONING_EFFORT = os.getenv("VC_REASONING_EFFORT", "low")              # gpt-oss hidden reasoning: low | medium | high
# Planning (choosing the Investigator's next tool) gains most from extra thinking; drafting and checking stay low.
REASONING_EFFORT_PLAN = os.getenv("VC_REASONING_EFFORT_PLAN", "medium")
LLM_MAX_WAIT_SECONDS = int(os.getenv("VC_LLM_MAX_WAIT_SECONDS", "30"))   # longest pause on a rate limit before moving on
# Gemini's free plan sometimes hangs instead of answering; give up after this and try the next model
GEMINI_TIMEOUT_SECONDS = int(os.getenv("VC_GEMINI_TIMEOUT_SECONDS", "45"))
# Defect Investigator limits, so one investigation cannot run away with the free LLM allowance
INVESTIGATOR_MAX_TOOL_CALLS = int(os.getenv("VC_INVESTIGATOR_MAX_TOOL_CALLS", "8"))
INVESTIGATOR_TOKEN_BUDGET = int(os.getenv("VC_INVESTIGATOR_TOKEN_BUDGET", "40000"))
INVESTIGATOR_TIME_LIMIT_SECONDS = int(os.getenv("VC_INVESTIGATOR_TIME_LIMIT_SECONDS", "240"))
# The planner may not stop before this many tool calls while investigation questions remain untried
# (in testing it sometimes claimed "all questions addressed" without having called a tool).
INVESTIGATOR_MIN_TOOL_CALLS = int(os.getenv("VC_INVESTIGATOR_MIN_TOOL_CALLS", "4"))
# When the verifier rejects claims, the planner may look for better evidence before the brief is redrafted:
# up to this many drafts in all (so MAX_DRAFTS - 1 revisions), each with a few extra tool calls.
INVESTIGATOR_MAX_DRAFTS = int(os.getenv("VC_INVESTIGATOR_MAX_DRAFTS", "2"))     # 3 allows two revisions
INVESTIGATOR_REVISION_TOOL_CALLS = int(os.getenv("VC_INVESTIGATOR_REVISION_TOOL_CALLS", "2"))
# Supervisor: how many alerts it investigates per run and per day, and how long a brief stays fresh
SUPERVISOR_BATCH = int(os.getenv("VC_SUPERVISOR_BATCH", "3"))
# 0 (the default): no daily cap; each Supervisor run still investigates at most SUPERVISOR_BATCH alerts
SUPERVISOR_DAILY_INVESTIGATIONS = int(os.getenv("VC_SUPERVISOR_DAILY_INVESTIGATIONS", "0"))
SUPERVISOR_FRESH_DAYS = int(os.getenv("VC_SUPERVISOR_FRESH_DAYS", "7"))
# Off: investigations run only when a person starts one from the site (Run, Supervisor or Send back). The
# pipeline (Airflow, or run_pipeline.py) refreshes the data and alerts but investigates nothing.
# 1 lets the pipeline end with a Supervisor run again.
AUTO_SUPERVISE = os.getenv("VC_AUTO_SUPERVISE", "0").strip().lower() in ("1", "true", "yes", "on")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# gemini-2.5-flash was retired on 1 Dec 2026 (its requests now go to the weaker 3.5 Flash-Lite).
# 3.8 Flash is the strongest free model but is often busy (503); 3.6 Flash is the steady fallback.
GEMINI_MODEL = os.getenv("VC_GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_FALLBACK_MODEL = os.getenv("VC_GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")
# OpenAI (paid, prepaid credit): the roles listed in VC_OPENAI_ROLES use it first; every other role keeps it
# as a backup after Groq. Without a key nothing changes.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("VC_OPENAI_MODEL", "gpt-6.2-sol")
# verify too: in testing the free gpt-oss-20b passed an off-topic citation that gpt-6.2-sol rejected
OPENAI_ROLES = [r.strip() for r in os.getenv("VC_OPENAI_ROLES", "plan,draft,verify").split(",") if r.strip()]
# $ per 1M tokens (input, output), for cost reporting; free Groq and Gemini models cost nothing
MODEL_PRICES = {"gpt-6.2-astra": (8.0, 40.0), "gpt-6.2-sol": (2.0, 10.0), "gpt-6.1-terra": (1.0, 5.0),
                "gpt-6-luna": (0.10, 0.50)}
# Evaluation: a stronger model than the verifier re-checks published claims, so the verifier is not marking
# its own work
EVAL_JUDGE_MODEL = os.getenv("VC_EVAL_JUDGE_MODEL", "gpt-6.2-astra")

# ---------------------------------------------------------------- snowflake (dbt target + raw loader)
# Key-pair login when SNOWFLAKE_PRIVATE_KEY_PATH is set, otherwise password.
SNOWFLAKE_ACCOUNT = os.getenv("SNOWFLAKE_ACCOUNT", "")
SNOWFLAKE_USER = os.getenv("SNOWFLAKE_USER", "")
SNOWFLAKE_PASSWORD = os.getenv("SNOWFLAKE_PASSWORD", "")
SNOWFLAKE_PRIVATE_KEY_PATH = os.getenv("SNOWFLAKE_PRIVATE_KEY_PATH", "")
# The key itself (the whole .p8 file, BEGIN and END lines included), for hosts that have no key file,
# such as Streamlit Community Cloud secrets. Used only when SNOWFLAKE_PRIVATE_KEY_PATH is empty.
SNOWFLAKE_PRIVATE_KEY = os.getenv("SNOWFLAKE_PRIVATE_KEY", "")
SNOWFLAKE_ROLE = os.getenv("SNOWFLAKE_ROLE", "TRANSFORMER")
# Role the AI agents' tools query with: read-only on MARTS and ML (see docs/Vroomcheck_New_Account_Setup.sql)
SNOWFLAKE_AGENT_ROLE = os.getenv("SNOWFLAKE_AGENT_ROLE", "VROOMCHECK_READER")
SNOWFLAKE_WAREHOUSE = os.getenv("SNOWFLAKE_WAREHOUSE", "VROOMCHECK_WH")
SNOWFLAKE_DATABASE = os.getenv("SNOWFLAKE_DATABASE", "VROOMCHECK")

# ---------------------------------------------------------------- vector database (Pinecone)
# Semantic search for the agents, dashboard and MCP tools. Snowflake keeps the vectors as the system
# of record; Pinecone holds a synced copy (scripts/sync_pinecone.py). Without a key, search falls back
# to Snowflake's VECTOR_COSINE_SIMILARITY, so teammates and CI need no Pinecone account.
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX = os.getenv("VC_PINECONE_INDEX", "vroomcheck")
PINECONE_CLOUD = os.getenv("VC_PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("VC_PINECONE_REGION", "us-east-1")      # the free Starter plan's only region
VECTOR_STORE = os.getenv("VC_VECTOR_STORE", "pinecone" if PINECONE_API_KEY else "snowflake").lower()

# ---------------------------------------------------------------- external APIs
VPIC_DECODE_URL = "https://vpic.nhtsa.dot.gov/api/vehicles/DecodeVinValues/{vin}?format=json"
RECALLS_API_URL = "https://api.nhtsa.gov/recalls/recallsByVehicle"
