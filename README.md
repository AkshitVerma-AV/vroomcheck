# Vroomcheck

[![CI](https://github.com/AkshitVerma-AV/vroomcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/AkshitVerma-AV/vroomcheck/actions/workflows/ci.yml)

**Early warning for vehicle safety defects hidden in public complaint data**

DAMG 6300: Gen AI with LLMs in Data Engineering, Fall 2026. Rudrang Gade, Ethan Gomes, Akshit Verma.

> **Business question:** Can we detect emerging safety defects from public complaints early
> enough to act before a recall, with every alert traceable to evidence?

Statistics detect, AI explains, and a verifier checks every claim.

---

## 1. Actual data in the project (Snowflake database `VROOMCHECK`, NHTSA snapshot of 21 Oct 2026)

| Schema | Table | Rows |
|---|---|---:|
| RAW | `RAW_COMPLAINTS` | 1,114,946 |
| RAW | `RAW_RECALLS` | 246,253 |
| RAW | `RAW_INVESTIGATIONS` | 154,439 |
| RAW | `RAW_TSBS` | 5,309,250 |
| MARTS | `FCT_COMPLAINTS` (in scope: passenger vehicles, MY2015+) | 370,950 |
| MARTS | `FCT_RECALLS` (in-scope vehicle recall campaigns since 2010) | 5,405 |
| MARTS | `FCT_INVESTIGATIONS` | 2,738 |
| MARTS | `FCT_TSBS` (bulletins touching MY2015+) | 108,361 |
| MARTS | `DIM_VEHICLE` (67 makes, 2,890 make-model lines) | 18,704 |
| ML | `COMPLAINT_EMBEDDINGS` / `RECALL_EMBEDDINGS` (384-d MiniLM, `VECTOR(FLOAT, 384)`) | 351,157 / 13,701 |
| ML | `CLUSTERS` / `CLUSTER_MEMBERS` | 1,846 / 97,144 |
| ML | `VEHICLE_COMPONENT_INDICATOR` / `INDICATOR_EVENTS` (ESV26-289) | 520,629 / 2,518 |
| ML | `AGENT_RUNS` / `BRIEF_RUNS` (agent step log, one brief per run; started 1 Dec 2026) | 42 / 3 |

Freshness: latest complaint received 2026-10-19, latest recall 2026-10-14.
Pinecone index `vroomcheck` (serverless, AWS us-east-1): 351,157 complaint vectors and the 5,405 in-scope recall vectors, in sync with Snowflake (checked 1 Dec 2026).
Stored in Snowflake: about 1.2 GB (RAW 382 MB, MARTS 216 MB, ML 559 MB). Raw downloads are 3.8 GB.

## 2. Data sources and how they are collected

All data is public and comes from NHTSA. Field layouts are in [docs/nhtsa_layouts](docs/nhtsa_layouts).

| Dataset | Source file(s) | Role |
|---|---|---|
| Owner complaints | `static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_{2015-2019,2020-2024,2025-2026}.zip` | **Early signal**: free-text narratives |
| Recalls | `.../rcl/FLAT_RCL_POST_2010.zip` | **Ground truth** for back-testing |
| Investigations | `.../inv/FLAT_INV.zip` | **Timeline check**: when NHTSA itself opened a probe |
| Service bulletins | `.../tsbs/TSBS_RECEIVED_{...}.zip` | **Extra evidence** for the briefs |
| vPIC VIN decoder | `vpic.nhtsa.dot.gov/api/vehicles/DecodeVinValues/{vin}` | VIN to make, model and year (live) |
| Recalls API | `api.nhtsa.gov/recalls/recallsByVehicle` | Live cross-check of warehouse recalls |

Collection runs in [vroomcheck/ingestion](vroomcheck/ingestion):
1. **`download.py`** streams each zip and keeps an ETag manifest, so only files that NHTSA has republished get downloaded again.
2. **`load_raw.py`** loads the tab-delimited files into `raw.*` as VARCHAR, adds lineage columns, and keeps unparseable rows in `raw._load_rejects` (currently 0).
3. **`quality_checks.py`** is a data-quality gate of 19 checks that writes to `raw._dq_results`. If a critical check fails, the pipeline stops before dbt runs. The same checks run on Snowflake RAW (`--target snowflake`), and a full `load_raw_snowflake.py` load ends with them.

## 3. Data model

![Vroomcheck data model: a star schema of four fact tables (complaints, recalls, investigations, service bulletins) joined through six bridge tables to the conformed dim_vehicle, plus dim_component and dim_date](docs/Vroomcheck_Data_Model.png)

The full ER diagrams are in [docs/data_model.md](docs/data_model.md). In short:

* **Star schema (gold)**: `fct_complaints`, `fct_recalls`, `fct_investigations` and `fct_tsbs`, joined through bridge tables to the conformed `dim_vehicle` (key: `md5(make|model|year)`) and `dim_component` (the component ontology seed).
* **Explicit links in the data**:
  * investigation to recall, via `CAMPNO`
  * complaint to recall, via `referenced_campno`, pulled out of the narrative text (27,959 complaints cite a campaign)
* **ML layer**: embeddings, clusters, monthly spike scores, recall matches, alerts and back-test results.

## 4. Architecture

![Vroomcheck ML layer on Snowflake: dbt marts feed the embeddings, clusters, the ESV26-289 indicator, model-year test, alerts and back-test in the VROOMCHECK database, read by the Streamlit dashboard, MCP server, LangGraph agents and Snowsight SQL](docs/Vroomcheck_ML_Layer_on_Snowflake.png)

Simplified flow:

```mermaid
flowchart LR
  subgraph DE[Data engineering]
    A[NHTSA flat files<br/>complaints · recalls<br/>investigations · TSBs] --> B[Ingest<br/>ETag-incremental download<br/>raw load · DQ gate]
    B --> C[(Snowflake warehouse<br/>RAW · STAGING · MARTS · ML<br/>dbt staging → marts<br/>component ontology)]
  end
  subgraph AI[AI engineering]
    C --> D[Detect<br/>MiniLM embeddings<br/>HDBSCAN per vehicle line<br/>causal Poisson spike test<br/>recall matching]
    D --> P[(Pinecone<br/>vector index)]
    D --> E[Agents · LangGraph<br/>Investigator: plan → tools → reflect<br/>quick brief · writer → verifier]
    P --> E
    E --> F[Deliver<br/>Streamlit dashboard<br/>MCP server · VIN check]
    C --> E
    C --> F
  end
  G[[Airflow DAG · daily]] -.-> B
```

**Detection (`vroomcheck/detection`)**
* `embed.py`: strips call-centre boilerplate ("THE CONTACT OWNS A…"), then embeds narratives with `all-MiniLM-L6-v2` on the GPU (~860 texts/s on an RTX 3060, ~38 texts/s on CPU). Runs incrementally.
* `cluster.py`: one HDBSCAN run per vehicle line (make + model, model years pooled), after PCA to 32 dimensions. Each cluster gets a keyword label from class-based TF-IDF. Clusters regularly mix component labels, which shows owners file the same failure under different components (median component purity is 64%).
* `spike.py`: a causal test. It compares the last 3 months with a 12-month baseline, adjusts for fleet growth of the rest of the vehicle line, and runs a Poisson tail test. Clusters are then linked to recalls in two ways:
  * **cited**: at least 20% of the cluster's complaints cite the campaign number
  * **semantic**: cosine similarity, re-ranked with component agreement and timing

  The result is one status per cluster: `EMERGING`, `RECALLED`, `WATCH` or `NON-DEFECT`.
* `indicator.py`: the fleet-normalised D/P indicator from ESV26-289 (see *Research paper implementation* below), scored for every make × model × component per month.
* `model_years.py`: the paper's binomial test, naming the model years each cluster is concentrated in.
* `backtest.py`: answers competency question 04 against historical recalls.
* `compare.py`: reruns the back-test under each detector (`VC_DETECTOR` = `poisson`, `paper`, `combined` or `either`) and prints the before/after table.

**Agents (`vroomcheck/agents/graph.py`, LangGraph)**
1. `signal_agent` pulls cluster statistics plus the most representative and most harmful complaints.
2. `retrieval_agent` (RAG) asks Pinecone for the most similar past recalls from any manufacturer, then reads the full records from Snowflake by ID. It also adds recalls, TSBs and investigations on the same vehicle line.
3. `drafting_agent` has `openai/gpt-oss-120b` (via Groq) write a JSON brief in which every claim cites typed IDs (`C-`, `R-`, `T-`, `I-`).
4. `verifier_agent` is the guardrail. It rejects claims whose IDs are missing or unknown, and claims the LLM judge (`openai/gpt-oss-20b`) finds unsupported, checking each record's dates, status and makes as well as its text (a closed investigation can't be called active). It checks the summary too. If more than 30% of claims, or the summary, are rejected, the graph loops back to drafting with the verifier's reasons (at most 2 attempts). Only verified claims are published, and a summary that still fails is rebuilt from them.

With no API key, drafting falls back to a deterministic template and the verifier still runs.

**Defect Investigator (`vroomcheck/agents/investigator.py`, LangGraph).** An agent that decides for itself how to investigate an alert, instead of always running the same four steps:
1. **Start**: it reads the alert's statistics and its three most typical complaints, so the planner knows what owners actually report.
2. **Plan, act, reflect**: `openai/gpt-oss-120b`, at medium reasoning effort, picks one of the seven tools and says why. The tool runs on the read-only role, then the planner reads the result and picks the next tool, or stops. Each turn it sees the questions no tool has been tried for yet: affected model years, severity, similar past recalls, NHTSA investigations, service bulletins, the fleet trend, and other owner reports.
3. **Write and verify**: the writer drafts a cited brief with the failing component, affected model years and severity, and the verifier checks every claim and the summary.
4. **Revise**: if too many claims, or the summary, are rejected, they go back to the planner with what they cited and why they failed. It may make up to two more tool calls to find evidence that settles them. Then the writer redrafts, keeping the verified claims.

Safeguards:
* **Numbers are citable.** The alert's statistics are the record `A-ALERT`, and each numeric tool result is an `F-` record (`F-MODEL-YEARS`, `F-HARM`, `F-TREND-…`), so every figure in a brief traces to a record the verifier checks.
* **Limits**: at most 8 tool calls, 40K tokens and 4 minutes per run; one revision (`VC_INVESTIGATOR_MAX_DRAFTS`); a stop after three failed calls in a row; repeat calls skipped.
* **Guardrail**: below 4 tool calls (`VC_INVESTIGATOR_MIN_TOOL_CALLS`), a "finish" while basic checks are untried is replaced by the next check. In testing the planner sometimes claimed "all questions addressed" without having called a tool.
* **Safe recommendations**: actions are regulator-style (a preliminary evaluation, manufacturer field and warranty data, an existing recall remedy). A check before publishing replaces any action that tells owners to disable or switch off a safety system.
* **Traceable**: every plan, tool call, reflection and revision is logged with its reason, and the Agent Console replays the run.

Run it from *Agent Console* (choose *Investigator*, then *Run agents*), or with `python -m vroomcheck.agents.investigator TOYOTA__TACOMA__001`. A run takes about 21–24K tokens and about a minute.

**Models (`vroomcheck/agents/llm.py`).** Each role has its own model: planning and drafting use `openai/gpt-oss-120b`, verifying uses the faster `openai/gpt-oss-20b`. Groq counts rate limits per model, so the split roughly doubles the free daily budget. On a rate limit the client waits briefly, then falls back to the other Groq model, then Gemini 3.8 Flash and Gemini 3.6 Flash. Any role can be pointed at another model with `VC_MODEL_<ROLE>=provider:model`. A brief takes about 13K tokens and 10 to 25 seconds.

**Tool library (`vroomcheck/agents/tools.py`).** Seven read-only tools for the Investigator agent and LLM function calling: `search_complaints`, `similar_recalls`, `p_score_history`, `affected_model_years`, `related_tsbs`, `related_investigations` and `harm_counts`. Inputs are validated, results are capped at 20 rows and 300 characters of text, and every record comes back with its citation ID.

**Guardrails and audit.** Agent queries run as the read-only Snowflake role `VROOMCHECK_READER`: it can read MARTS and ML and write only briefs and run logs, so no agent or tool can change or delete warehouse data. Every step (agent, model or tool, tokens, seconds, status) is logged to `ML.AGENT_RUNS` under the run ID printed on the brief, and each run's brief is kept in `ML.BRIEF_RUNS`. The dashboard's **Agent Console** runs the agents on an alert and replays any past run step by step, with the brief it produced and the evidence behind every citation.

## 5. Tech stack

| Concern | Pitch | Implemented now |
|---|---|---|
| Ingestion | Python loaders, Airflow | Python loaders ✅, Airflow DAG ✅ ([airflow/](airflow); Docker, since Airflow does not run natively on Windows) and an equivalent local runner `scripts/run_pipeline.py` |
| Warehouse | Snowflake, Iceberg | Snowflake ✅: RAW, REF, STAGING, MARTS, ML and ML_BEFORE in database `VROOMCHECK`, X-Small warehouse `VROOMCHECK_WH` (`VC_BACKEND=snowflake`, the default). A local DuckDB target is kept only for offline dbt development |
| Transform | dbt Core | dbt Core 1.12 with dbt-snowflake: 18 models (4 staging views, 14 mart tables), 5 seeds, 64 tests ✅ |
| Embeddings | sentence-transformers, HDBSCAN | sentence-transformers 6.2 + scikit-learn HDBSCAN ✅ |
| Agents and RAG | LangGraph | LangGraph 1.2 ✅: the Defect Investigator (plans its own tool calls, reflects, revises rejected claims), the quick signal → retrieval → drafting → verifier graph, a 7-tool library, the read-only `VROOMCHECK_READER` role, the `ML.AGENT_RUNS` run log with per-run briefs, and the Agent Console page. RAG retrieves from Pinecone, then reads the records from Snowflake by ID |
| Vector database | Pinecone | Pinecone ✅: serverless index `vroomcheck` (384-d, cosine) with namespaces `complaints` (351,157) and `recalls` (5,405), synced incrementally from Snowflake by `scripts/sync_pinecone.py` (pipeline step `pinecone`). It serves semantic search to the agents, dashboard and MCP tools. On 20 test queries it returned the same top 10 as Snowflake's exact search, with a median of 0.07 s against 0.56 s. Snowflake stays the system of record and the automatic fallback (`VC_VECTOR_STORE=pinecone\|snowflake`) |
| LLMs | Llama (Groq), Gemini | Groq ✅: `openai/gpt-oss-120b` (planning, drafting) and `openai/gpt-oss-20b` (verifier). Groq retired Llama 3.3 70B on 16 Aug 2026, and gpt-oss-120b is its replacement. Gemini 3.8 Flash and 3.6 Flash are the backup ✅. **Needs `GROQ_API_KEY` in `.env`** |
| Integration | MCP server | `mcp_server/server.py`, 6 tools ✅ |
| Interface | Streamlit | `app/streamlit_app.py`, 7 views including the Agent Console ✅ |

## 6. Current results

**Competency Q1: emerging, unrecalled patterns.** 108 clusters are EMERGING (644 are RECALLED, 1,039 WATCH, 55 NON-DEFECT). The top of the list includes:
* Jeep Wrangler 4xe: loss of power in electric mode
* Honda Prologue: automatic braking
* Toyota Tacoma: door handles
* Acura MDX / TLX: transfer-case leaks
* Jeep Grand Cherokee: forward-collision false braking
* Ford F-250 SD: engine-bay smoke and flames
* VW ID.4: unintended acceleration while parking

**Competency Q2: VIN check.** Warehouse recall counts match the live NHTSA Recalls API exactly in spot checks (2021 Wrangler 15/15, 2020 Model Y 24/24, 2020 F-150 11/11).

**Competency Q3: similar past recalls.** For clusters whose complaints cite a campaign number, the correct recall is the top semantic match for 46% of clusters (89 labelled clusters; 27% before re-ranking with component agreement and timing).

**Competency Q4: back-test**, over 3,230 in-scope recalls since 2017. 440 of them are detectable, meaning they have a matched cluster with at least 5 complaints before the recall.

| Metric | Target | Now |
|---|---|---|
| Past recalls flagged before the recall date (of detectable) | ≥ 50% | **35%** (153 of 440) ❌, 58% with `either` (see below) |
| Median early-warning lead time | ≥ 3 months | **9.0 months** ✅ |
| Lead over NHTSA opening an investigation (median) | none | **11.1 months** |
| Brief claims that cite a real ID | 100% | **100%** ✅ (enforced by the verifier) |

Tuning history:
* Spike test: going from thresholds 6 / 2.5 / 1e-3 to 4 / 2.0 / 1e-2 raised coverage from 29% to about 51% when any earlier alert counted.
* With the stricter rule that an alert must fall within the 24 months before the recall, coverage is 35%.

**Defect Investigator: five test investigations (2 Dec 2026).**

| Alert | Risk | Key finding | Tool calls | Claims verified | Tokens · time |
|---|---|---|---:|---:|---|
| Toyota Tacoma | HIGH | Interior door handles break and trap the driver; MY2025 has 49 complaints against 5.3 expected (p = 6×10⁻⁴⁰) | 6 | 6 of 6 | 21K · 49 s |
| Jeep Wrangler 4xe | MEDIUM | Power loss and mode switching that began after Jeep's own 68C software recall | 6 | 5 of 5 | 23K · 63 s |
| Honda Prologue | HIGH | Phantom automatic braking; MY2024 elevated (p = 0.004); a similar Mazda recall, 24V349000 | 6 | 6 of 6 | 21K · 65 s |
| VW ID.4 | HIGH | Unintended acceleration while parking; 75 crashes and 45 injured; MY2023 elevated (p = 2.5×10⁻¹⁰); a similar Hyundai recall, 23V589000 | 7 | 6 of 6 | 24K · 75 s |
| Hyundai Santa Fe Hybrid | MEDIUM | Loss of propulsion at highway speed; MY2025 has 41 complaints against 14.2 expected; similar Honda and Toyota recalls | 7 | 5 of 5 | 24K · 64 s |

Testing found and fixed four problems: numbers with nothing to cite, a planner that stopped early with a false reason (the guardrail stepped in on three of the five alerts), NHTSA investigations never being checked, and one brief advising owners to disable automatic braking. The main remaining weak point is that the verifier checks whether a claim is supported, not whether its evidence is about the same failure: the VW ID.4 brief cites bulletins about unwanted braking for a defect of unwanted acceleration.

**Known limitations.** Clusters are built on the full history, so cluster membership uses some post-recall information. The spike test itself is strictly causal. Clusters cover about 28% of complaints; the rest is HDBSCAN noise.

### Research paper implementation: ESV26-289

Paper: Jones, Kempegowda, Krivo and Ng, *A Check Engine Light for the Automotive Industry: Detecting Automotive Failures from Consumer Complaints and Online Forums*, NHTSA ESV ([ESV26-289](https://static.nhtsa.gov/esv/pdf/ESV/Proceedings/28/ESV26-289.pdf)).

What we took from it:
* **The D/P indicator** (`detection/indicator.py`). For each vehicle line and component, the vehicle's share of its own complaints is compared with the rest of the fleet's share using Cohen's h, scaled by ln(trailing-year count), and mapped to P in (-1, 1). An alert needs the paper's sustained-elevation test: the 6-month mean of 0.5(P+1) above 0.65 at 99% confidence, with more than 3 complaints in the trailing year. Flags under 12 months apart merge into events. The original Poisson test only compares a cluster with its own past; the indicator compares the vehicle with the rest of the fleet, so a best-seller is not flagged just for selling a lot.
* **The binomial model-year test** (`detection/model_years.py`): the affected model years of each alert.

Choices the paper leaves open, and ours: monthly instead of daily windows (6 months for 180 days); the vehicle's own complaint share; Cohen's h as the effect size for proportions; natural log; the vehicle left out of its own baseline.

A, B and C run as SQL inside Snowflake (`ML.VEHICLE_COMPONENT_INDICATOR`, `ML.INDICATOR_EVENTS`, `ML.CLUSTER_MODEL_YEARS`). Snowflake has no normal or t distribution functions, so Phi uses the Abramowitz & Stegun 26.2.17 approximation (error < 7.5e-8) and the 6-month t-test uses the exact closed form for 5 degrees of freedom; the binomial tail is summed exactly from a log-factorial table. Against the pandas reference implementation, all 520,629 indicator rows, 2,518 events and 12,871 model-year rows agree on every flag.

Before vs after, same clusters, recalls and back-test window (`python -m vroomcheck.detection.compare`):

| Detector | Flagged early (of 440) | Median lead | EMERGING alerts | Alert months per 1,000 | Alerts then recalled | Detect step |
|---|---|---|---|---|---|---|
| `poisson` (before) | 153 (34.8%) | 9.0 mo | 108 | 17.2 | 10.5% | 17.7 s |
| `paper` | 194 (44.1%) | 20.2 mo | 433 | 204.2 | 10.0% | 15.2 s |
| `combined` (both) | 59 (13.4%) | 11.5 mo | 43 | 6.5 | 11.7% | 17.3 s |
| `either` | 254 (57.7%) | 17.2 mo | 485 | 214.9 | 10.4% | 15.1 s |

The table is stored in `ML.DETECTOR_COMPARISON`, and the original detector's results are kept as a zero-copy clone in `ML_BEFORE`, so the "before" stays reproducible. Detect-step times are on the X-Small warehouse. The indicator itself takes 6.1 s in Snowflake SQL for the whole fleet. It finds more recalls in advance, but it flags vehicle-component pairs that stay elevated for years, so it raises about 12 times as many alert months without improving the share of alerts followed by a recall. Requiring both signals has the reverse trade-off. `poisson` stays the default; `either` is the choice if catching more recalls matters more than review workload.

Affected model years against the years each matched recall covers (663 recalled clusters):

| Method | Years named | Precision | Recall | Jaccard |
|---|---|---|---|---|
| Cluster span (before) | 7.6 | 0.355 | 0.967 | 0.338 |
| Binomial test (after) | 2.9 | 0.540 | 0.545 | 0.362 |

As in the paper, the binomial test is conservative: it names fewer years, and more of them are right.

Limitation found while testing: complaint shares sum to one, so a surge in one component lowers every other component's baseline. With about a thousand vehicle lines the effect is small, but in a small fleet it produces false flags (see `tests/test_core.py`).

**Next steps**
* Rolling (time-sliced) re-clustering to remove the post-recall leakage above.
* Use a recall's affected-population size (POTAFF) to normalise rates.
* LLM-written cluster labels.
* Hybrid (keyword + vector) search in Pinecone and a retrieval evaluation (top-5 accuracy on complaints that cite their recall).
* A Supervisor agent and a human approval step on top of the Investigator.
* A relevance check in the verifier: a claim's evidence must be about the same failure, not only support the wording.
* CD: CI (lint, unit tests and a dbt parse on every push, [`.github/workflows/ci.yml`](.github/workflows/ci.yml)) is in place; next is a `dbt build` against Snowflake and deployment.

## 7. How to run

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
# optional GPU: .venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
cp .env.example .env            # add GROQ_API_KEY for LLM briefs; GEMINI_API_KEY and PINECONE_API_KEY are optional
.venv/Scripts/python scripts/run_pipeline.py              # full pipeline, ~25 min on GPU
.venv/Scripts/python scripts/run_pipeline.py --from detect # re-score only
.venv/Scripts/streamlit run app/streamlit_app.py           # dashboard at http://localhost:8501
.venv/Scripts/python -m pytest -q tests                    # unit tests
.venv/Scripts/python scripts/sync_pinecone.py --check     # compare Pinecone with Snowflake (the pipeline syncs new vectors itself)
```

Without `PINECONE_API_KEY`, semantic search uses Snowflake's `VECTOR_COSINE_SIMILARITY` instead, with the same results.

On macOS or Linux, use `.venv/bin/` in place of `.venv/Scripts/` (for example `.venv/bin/streamlit run app/streamlit_app.py`).

**Setting up Snowflake.** In a new Snowflake account, run [docs/Vroomcheck_New_Account_Setup.sql](docs/Vroomcheck_New_Account_Setup.sql) in a Snowsight worksheet as ACCOUNTADMIN. It creates the X-Small warehouse `VROOMCHECK_WH` (auto-suspend after 60 s), the `VROOMCHECK` database, the `TRANSFORMER` role, the `RAW` schema, the key-pair service user `VROOMCHECK_DBT` and the read-only agent role `VROOMCHECK_READER`. Then set these in `.env`:

```bash
SNOWFLAKE_ACCOUNT=<orgname-accountname>
SNOWFLAKE_USER=VROOMCHECK_DBT
SNOWFLAKE_PRIVATE_KEY_PATH=<full path to rsa_key.p8>   # private key stays outside the repo
SNOWFLAKE_ROLE=TRANSFORMER
SNOWFLAKE_WAREHOUSE=VROOMCHECK_WH
SNOWFLAKE_DATABASE=VROOMCHECK
VC_DBT_TARGET=snowflake
```

Rebuilding the whole project in a new account took about 7 minutes, with the embeddings and clusters copied by `scripts/migrate_ml_to_snowflake.py` instead of recomputed; every table matched the old account's row counts and all 19 quality checks passed.

**Running on Snowflake.** Everything reads and writes Snowflake when `VC_BACKEND=snowflake` (the default) and the `SNOWFLAKE_*` settings above are in `.env`. The pipeline then runs the Snowflake raw loader with its 19-check gate, dbt with `--target snowflake`, and the ML steps against `VROOMCHECK.ML`. Embeddings and HDBSCAN still run in Python, since Snowflake has neither MiniLM nor HDBSCAN, but read and write only Snowflake. To copy an existing local ML layer into Snowflake instead of recomputing it:

```bash
.venv/Scripts/python scripts/migrate_ml_to_snowflake.py    # embeddings, clusters, members and briefs -> VROOMCHECK.ML
.venv/Scripts/python scripts/run_pipeline.py --only indicator      # A + C in Snowflake SQL
.venv/Scripts/python scripts/run_pipeline.py --only model_years    # B in Snowflake SQL
.venv/Scripts/python scripts/run_pipeline.py --only detect         # spike test, recall matching, alerts
.venv/Scripts/python scripts/run_pipeline.py --only backtest
.venv/Scripts/python -m vroomcheck.detection.compare              # before vs after, on Snowflake
```

**Getting the data without rebuilding it.** The NHTSA zips (291 MB) and a built local warehouse file (1.4 GB, for offline use) are too large for git. They are published as assets of the [`data-2026-10-21` release](https://github.com/AkshitVerma-AV/vroomcheck/releases/tag/data-2026-10-21) instead. With the GitHub CLI logged in:

```bash
.venv/Scripts/python scripts/fetch_data_snapshot.py                 # zips + ready-built warehouse: open the dashboard straight away
.venv/Scripts/python scripts/fetch_data_snapshot.py --no-warehouse  # zips only, then: scripts/run_pipeline.py --from load
```

The MCP server is registered in [.mcp.json](.mcp.json) and starts with `python -m mcp_server.server`. Its tools:
* `list_emerging_defects`
* `get_defect_brief`
* `check_vin`
* `similar_past_recalls`
* `backtest_summary`
* `search_complaints`

Step timings on an RTX 3060 laptop:

| Step | Time |
|---|---|
| Download | ~2 min |
| Raw load | ~50 s |
| dbt (seed, run, test) | ~1.5 min |
| Embed | ~10 min |
| Cluster | ~4 min |
| Detect, back-test and briefs | ~1.5 min |

## 8. Demo script (≈10 min)

1. **Data**: open *Data & pipeline* and show the row counts by layer and the DQ gate. In Snowsight, show the `VROOMCHECK` database (RAW, MARTS, ML) and one raw narrative.
2. **Model**: walk through [docs/data_model.md](docs/data_model.md) and the dbt lineage (`dbt docs generate && dbt docs serve` in `dbt/vroomcheck`).
3. **Pipeline**: show [airflow/dags/vroomcheck_dag.py](airflow/dags/vroomcheck_dag.py), then run `scripts/run_pipeline.py --from detect` live.
4. **Detect**: open *Emerging defects* and pick the Jeep Wrangler cluster. Show the spike chart, the representative complaints and the similar past recalls.
5. **Explain**: open *Agent Console* and press *⭐ Replay the demo run* (the VW ID.4 investigation, replayed from `app/demo_run.json`, so it spends no tokens and doesn't depend on Groq). Walk through how the Investigator chose its tools and why, the guardrail step, and the verified claims; open a citation to show the real complaint, or `F-MODEL-YEARS` for the model-year test. If time allows, run the *Quick brief* live for comparison.
6. **Check a vehicle**: enter a VIN.
7. **Prove it**: open *Back-test*, show the lead-time histogram and pick a recall to see its alert timeline. Then run the before vs after queries live in Snowsight from [docs/Vroomcheck_Demo_Worksheet.sql](docs/Vroomcheck_Demo_Worksheet.sql) (model years, a merged event, the four-detector back-test, the overlap and the alert workload).
8. **Integration**: call the MCP tools from any MCP-compatible client, e.g. `check_vin`.

## Repository layout

```
vroomcheck/       python package: config, db, ingestion/, detection/, agents/, services/
dbt/vroomcheck/   dbt project: staging, marts, seeds (component ontology, vehicle scope, name aliases), tests, macros
airflow/          DAG + docker-compose
mcp_server/       MCP server
app/              Streamlit dashboard (7 views, including the Agent Console)
scripts/          local pipeline runner, Pinecone sync, Snowflake migration, demo-run saver, Ask Vroomcheck answer check
tests/            unit tests (spike causality, ESV26-289 indicator and model years, verifier guardrail, cleaning,
                  LLM fallback, agent tools, the Investigator loop and guardrails, vector store, run log,
                  Snowflake reconnects, Ask Vroomcheck test questions)
docs/             data model, NHTSA field layouts, architecture diagrams, Snowflake setup and demo SQL,
                  presentation deck (v3) and speaker guides
```
