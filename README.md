# Vroomcheck

[![CI](https://github.com/AkshitVerma-AV/vroomcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/AkshitVerma-AV/vroomcheck/actions/workflows/ci.yml)

**Early warning for vehicle safety defects hidden in public complaint data**

DAMG 6300: Gen AI with LLMs in Data Engineering, Fall 2026. Rudrang Gade, Ethan Gomes, Akshit Verma.

> **Business question:** Can we detect emerging safety defects from public complaints early
> enough to act before a recall, with every alert traceable to evidence?

Statistics detect, AI explains, a verifier checks every claim, and an analyst approves the brief before it is published.

---

## 1. Actual data in the project (Snowflake database `VROOMCHECK`, NHTSA data to 2 Dec 2026, loaded by the daily pipeline on 4 Dec)

| Schema | Table | Rows |
|---|---|---:|
| RAW | `RAW_COMPLAINTS` | 1,129,680 |
| RAW | `RAW_RECALLS` | 248,956 |
| RAW | `RAW_INVESTIGATIONS` | 154,518 |
| RAW | `RAW_TSBS` | 5,369,117 |
| MARTS | `FCT_COMPLAINTS` (in scope: passenger vehicles, MY2015+) | 379,497 |
| MARTS | `FCT_RECALLS` (in-scope vehicle recall campaigns since 2010) | 5,460 |
| MARTS | `FCT_INVESTIGATIONS` | 2,744 |
| MARTS | `FCT_TSBS` (bulletins touching MY2015+) | 109,727 |
| MARTS | `DIM_VEHICLE` (67 makes, 2,915 make-model lines) | 18,847 |
| ML | `COMPLAINT_EMBEDDINGS` / `RECALL_EMBEDDINGS` (384-d MiniLM, `VECTOR(FLOAT, 384)`) | 359,006 / 13,747 |
| ML | `CLUSTERS` / `CLUSTER_MEMBERS` | 1,857 / 98,117 |
| ML | `VEHICLE_COMPONENT_INDICATOR` / `INDICATOR_EVENTS` (ESV26-289) | 533,734 / 2,573 |
| ML | `AGENT_RUNS` / `BRIEF_RUNS` / `BRIEF_REVIEWS` (agent step log since 1 Dec 2026, one brief per run, analyst decisions; counted 4 Dec) | 1,959 / 59 / 14 |

Freshness: latest complaint received 2026-12-02, latest recall 2026-11-27 (the daily Airflow run of 4 Dec brought in 8,547 new in-scope complaints and 55 recalls; the 21 Oct snapshot is kept as a GitHub release).
Pinecone index `vroomcheck` (serverless, AWS us-east-1): 359,006 complaint vectors and 5,461 recall vectors, synced from Snowflake by the daily pipeline (4 Dec 2026).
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
  * complaint to recall, via `referenced_campno`, pulled out of the narrative text (28,544 complaints cite a campaign)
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
    D --> E[Agents · LangGraph<br/>Supervisor → Investigator<br/>plan → tools → reflect → verify<br/>quick brief · Ask Vroomcheck]
    P --> E
    E --> H{{Analyst review<br/>approve · reject · send back}}
    H --> F[Deliver<br/>Streamlit dashboards<br/>MCP server · VIN check]
    C --> E
    C --> F
  end
  G[[Airflow DAG · daily]] -.-> B
```

**Detection (`vroomcheck/detection`)**
* `embed.py`: strips call-centre boilerplate ("THE CONTACT OWNS A…"), then embeds narratives with `all-MiniLM-L6-v2` on the GPU (~860 texts/s on an RTX 3060, ~38 texts/s on CPU). Runs incrementally.
* `cluster.py`: one HDBSCAN run per vehicle line (make + model, model years pooled), after PCA to 32 dimensions. Each cluster gets a keyword label from class-based TF-IDF. Clusters regularly mix component labels, which shows owners file the same failure under different components (median component purity is 64%). **IDs stay stable** across re-clustering: HDBSCAN numbers its clusters afresh each run, so each new cluster takes the ID of the previous cluster it shares the most complaints with (at least half of the smaller one, one to one), and any other cluster gets a number never used before. In a test that re-clustered with 5% of complaints changed, HDBSCAN's own numbers moved for 9 of 12 Ford F-250 SD clusters; with the matching, 11 of 12 kept their ID and the twelfth got a new number, so briefs and reviews never point at a different failure.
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
3. `drafting_agent` has the writer model (see *Models* below) write a JSON brief in which every claim cites typed IDs (`C-`, `R-`, `T-`, `I-`), citing only records about the alert's failure.
4. `verifier_agent` is the guardrail. It rejects claims whose IDs are missing or unknown, and claims the LLM judge finds unsupported, checking each record's dates, status and makes as well as its text (a closed investigation can't be called active), and a complaint's mileage, crash, fire and injury fields. It also checks **relevance**: every cited recall, bulletin or investigation must be about the alert's failure, not just match the wording, or the claim is rejected as "Off-topic". This caught the VW ID.4 brief citing *unwanted braking* bulletins for an *unwanted acceleration* defect. It checks the summary too. If more than 30% of claims, or the summary, are rejected, the graph loops back to drafting with the verifier's reasons (at most 2 attempts). Only verified claims are published, and a summary that still fails is rebuilt from them.

With no API key, drafting falls back to a deterministic template and the verifier still runs.

**Defect Investigator (`vroomcheck/agents/investigator.py`, LangGraph).** An agent that decides for itself how to investigate an alert, instead of always running the same four steps:
1. **Start**: it reads the alert's statistics and its three most typical complaints, so the planner knows what owners actually report.
2. **Plan, act, reflect**: the planner model picks one of the eight tools and says why. The tool runs on the read-only role, then the planner reads the result and picks the next tool, or stops. Each turn it sees the questions no tool has been tried for yet: affected model years, severity, whether this vehicle already has a recall for the failure, similar past recalls from other makers, NHTSA investigations, service bulletins, the fleet trend, and other owner reports.
3. **Write and verify**: the writer drafts a cited brief with the failing component, affected model years and severity, and the verifier checks every claim and the summary.
4. **Revise**: if too many claims, or the summary, are rejected, they go back to the planner with what they cited and why they failed. It may make up to two more tool calls to find evidence that settles them. Then the writer redrafts, keeping the verified claims.

Safeguards:
* **Numbers are citable.** The alert's statistics are the record `A-ALERT`, and each numeric tool result is an `F-` record (`F-MODEL-YEARS`, `F-HARM`, `F-TREND-…`), so every figure in a brief traces to a record the verifier checks.
* **Limits**: at most 8 tool calls, 40K tokens and 4 minutes per run; one revision (`VC_INVESTIGATOR_MAX_DRAFTS`); a stop after three failed calls in a row; repeat calls skipped.
* **Guardrail**: below 4 tool calls (`VC_INVESTIGATOR_MIN_TOOL_CALLS`), a "finish" while basic checks are untried is replaced by the next check. In testing the planner sometimes claimed "all questions addressed" without having called a tool.
* **Safe recommendations**: actions are regulator-style (a preliminary evaluation, manufacturer field and warranty data, an existing recall remedy). A check before publishing replaces any action that tells owners to disable or switch off a safety system.
* **Traceable**: every plan, tool call, reflection and revision is logged with its reason, and the Agent Console replays the run.

Run it from the *Agent Console* (choose *Investigator*, then *▶ Run agents*; in the v2 dashboard, *Agents → Agent Console → ▶ Run*), or with `python -m vroomcheck.agents.investigator TOYOTA__TACOMA__001`. On `gpt-6.2-sol` a run takes about 77 s (median) and costs about $0.11; on the free Groq models about 23K tokens and 65 s.

**Supervisor (`vroomcheck/agents/supervisor.py`).** Decides which alerts to investigate first: *rank → triage → dispatch → report*.
* **Rank** uses fixed rules, so a serious alert is never skipped: a safety tier first (1 = deaths, fires, or 5+ injuries or crashes; 2 = some harm; 3 = none reported), then the alert's priority score. Alerts with a brief from the last 7 days are skipped (`VC_SUPERVISOR_FRESH_DAYS`), and at most 5 investigations run a day (`VC_SUPERVISOR_DAILY_INVESTIGATIONS`).
* **Triage**: the LLM writes, for each chosen alert, why it matters now and what to look at first. The note goes to the Investigator's planner as guidance.
* **Dispatch** runs the Investigator on each alert (3 per batch by default, `VC_SUPERVISOR_BATCH`); every brief then waits in the Review queue.

Run it from the Review queue (*▶ Run the Supervisor*), or with `python -m vroomcheck.agents.supervisor --dry-run` (ranking only, no LLM) or `--top 3`.

**Human approval (`vroomcheck/agents/review.py`).** An AI brief only counts as published once an analyst approves it. The *Review queue* page shows each alert's newest brief with three choices:
* **Approve** publishes it; the dashboards and the MCP tool `get_defect_brief` then show it as approved.
* **Reject** keeps it unpublished; a reason is required.
* **Send back** runs the Investigator again with the analyst's comment as guidance; the new brief waits for review.

Each decision is a row in `ML.BRIEF_REVIEWS` and a step in `ML.AGENT_RUNS`, so the chain Supervisor → Investigator → analyst → follow-up can be traced.

**Ask Vroomcheck (`vroomcheck/agents/ask.py`, Akshit).** Answers a plain-English question about the warehouse with one read-only SQL query: the LLM writes a single SELECT, guardrails check it, it runs on the read-only role, and the LLM writes the answer from the rows. Guardrails, parsed with `sqlglot` rather than a regex: exactly one SELECT or WITH statement, MARTS and ML tables only (no RAW, STAGING or system views), and at most 200 rows. A rejected query or a Snowflake error is sent back to the LLM (at most 2 retries); a question the tables can't answer gets "no matching data", never a guess. A test set of 25 questions with known answers is in `tests/ask_vroomcheck_questions.csv` (`scripts/score_ask_vroomcheck.py` scores the agent on it). A request to change data is refused. It is on both dashboards (v1: the **Ask Vroomcheck** page; v2: **Agents → Ask Vroomcheck**), which also replay the last 10 questions from the run log without calling the LLM, and it is the MCP tool `ask_vroomcheck`. Try it with `python -m vroomcheck.agents.ask "How many EMERGING alerts are there?"`.

**Models (`vroomcheck/agents/llm.py`).** Each role (plan, draft, verify) has its own model list. With `OPENAI_API_KEY` set, OpenAI **`gpt-6.2-sol`** comes first for the roles in `VC_OPENAI_ROLES` (default: all three). It is paid from prepaid credit, so it is used where quality matters: on the evaluation it never needed the planner guardrail (the free models needed it in 54% of runs), and as verifier it caught an off-topic citation that the free `gpt-oss-20b` passed. Behind it come the free models: Groq `openai/gpt-oss-120b` (plan, draft) and `openai/gpt-oss-20b` (verify), then Gemini 3.8 Flash and 3.6 Flash. On a rate limit, an error or exhausted credit, the client moves to the next model; with no key at all, drafting falls back to a template. Any role can be pointed at another model with `VC_MODEL_<ROLE>=provider:model`. Token prices are in `config.MODEL_PRICES`, so every run's cost can be worked out from `ML.AGENT_RUNS`.

**Tool library (`vroomcheck/agents/tools.py`).** Eight read-only tools for the Investigator agent and LLM function calling: `search_complaints`, `similar_recalls`, `vehicle_recalls`, `p_score_history`, `affected_model_years`, `related_tsbs`, `related_investigations` and `harm_counts`. `vehicle_recalls` lists up to 10 recalls already issued for the vehicle and model years, ranked by how closely their defect and consequence match the failure (the component is a small bonus, not a filter, since owners and NHTSA often file the same failure under different components), with a lower similarity bar (0.25) than other tools, because a recall naming the internal cause scores lower against owners' symptoms. Inputs are validated, results are capped at 20 rows and 300 characters of text, and every record comes back with its citation ID.

**Guardrails and audit.** Agent queries run as the read-only Snowflake role `VROOMCHECK_READER`: it can read MARTS and ML and write only briefs and run logs, so no agent or tool can change or delete warehouse data. Every step (agent, model or tool, tokens, seconds, status) is logged to `ML.AGENT_RUNS` under the run ID printed on the brief, and each run's brief is kept in `ML.BRIEF_RUNS`. Analyst decisions go to `ML.BRIEF_REVIEWS`. The dashboard's **Agent Console** runs the agents on an alert and replays any past run step by step, with the brief it produced, the evidence behind every citation (cited or found but not used), and a side-by-side comparison with another run.

## 5. Tech stack

| Concern | Pitch | Implemented now |
|---|---|---|
| Ingestion | Python loaders, Airflow | Python loaders ✅, daily Airflow DAG ✅ ([airflow/](airflow), in Docker: download → load → quality gate → dbt → indicator → embed → cluster → Pinecone → model years → detect → back-test → Supervisor). Each task runs one step of `scripts/run_pipeline.py`, so a local run does exactly the same |
| Warehouse | Snowflake, Iceberg | Snowflake ✅: RAW, REF, STAGING, MARTS, ML and ML_BEFORE in database `VROOMCHECK`, X-Small warehouse `VROOMCHECK_WH` (`VC_BACKEND=snowflake`, the default). A local DuckDB target is kept only for offline dbt development |
| Transform | dbt Core | dbt Core 1.12 with dbt-snowflake: 18 models (4 staging views, 14 mart tables), 5 seeds, 64 tests ✅ |
| Embeddings | sentence-transformers, HDBSCAN | sentence-transformers 6.2 + scikit-learn HDBSCAN ✅ |
| Agents and RAG | LangGraph | LangGraph 1.2 ✅: the Supervisor, the Defect Investigator (plans its own tool calls, reflects, revises rejected claims), the quick signal → retrieval → drafting → verifier graph, Ask Vroomcheck (guarded text-to-SQL), an 8-tool library, a verifier that checks support and relevance, human approval, the read-only `VROOMCHECK_READER` role, the `ML.AGENT_RUNS` run log with per-run briefs, and an evaluation (`scripts/evaluate_agents.py`). RAG retrieves from Pinecone, then reads the records from Snowflake by ID |
| Vector database | Pinecone | Pinecone ✅: serverless index `vroomcheck` (384-d, cosine) with namespaces `complaints` (359,006) and `recalls` (5,461), synced incrementally from Snowflake by `scripts/sync_pinecone.py` (pipeline step `pinecone`). It serves semantic search to the agents, dashboard and MCP tools. On 20 test queries it returned the same top 10 as Snowflake's exact search, with a median of 0.07 s against 0.56 s. Snowflake stays the system of record and the automatic fallback (`VC_VECTOR_STORE=pinecone\|snowflake`) |
| LLMs | Llama (Groq), Gemini | OpenAI `gpt-6.2-sol` ✅ first for planning, drafting and verifying (prepaid credit, about $0.10 per investigation), `gpt-6.2-astra` as the evaluation judge. Groq ✅: `openai/gpt-oss-120b` and `openai/gpt-oss-20b` (free; Groq retired Llama 3.3 70B on 16 Aug 2026, and gpt-oss-120b is its replacement). Gemini 3.8 Flash and 3.6 Flash ✅ as the last backup. **Needs `GROQ_API_KEY` in `.env`; `OPENAI_API_KEY` optional** |
| Integration | MCP server | `mcp_server/server.py`, 9 tools ✅; `get_defect_brief` says whether an analyst approved the brief, `ask_vroomcheck` answers plain-English questions with guarded SQL |
| Interface | Streamlit | Two dashboards ✅: `app/streamlit_app.py` (9 views, including the Agent Console, Review queue and Evaluation) and the redesigned `app/streamlit_app_v2.py` (Rudrang: Overview, Vehicles, VIN check, Search, Proof, Method, and an Agents tab with the same three agent pages) |

## 6. Current results

**Competency Q1: emerging, unrecalled patterns.** 92 clusters are EMERGING (654 are RECALLED, 1,057 WATCH, 54 NON-DEFECT), after the 4 Dec run (108 on the 21 Oct data). The top of the list by priority:
* Jeep Wrangler 4xe: loss of drive power (fuel / propulsion)
* Honda Prologue: phantom automatic braking (forward collision avoidance)
* Toyota Tacoma: interior door handles breaking (structure)
* Honda Pilot: steering
* Ram ProMaster, Range Rover Sport, Ford Bronco Sport: fuel / propulsion
* Ford Ranger and Kia Seltos: power train
* Jeep Grand Cherokee: phantom automatic braking (forward collision avoidance)

Alerts whose last spike is now more than 3 months old move to WATCH: the VW ID.4 (unintended acceleration), Ford F-250 SD (engine-compartment fires) and Range Rover (fuel-tank shield) alerts did on 4 Dec. Their briefs stay valid.

**Competency Q2: VIN check.** Warehouse recall counts match the live NHTSA Recalls API exactly in spot checks (2021 Wrangler 15/15, 2020 Model Y 24/24, 2020 F-150 11/11).

**Competency Q3: similar past recalls.** For clusters whose complaints cite a campaign number, the correct recall is the top semantic match for 46% of clusters (89 labelled clusters; 27% before re-ranking with component agreement and timing).

**Competency Q4: back-test**, over 3,290 in-scope recalls since 2017. 457 of them are detectable, meaning they have a matched cluster with at least 5 complaints before the recall.

| Metric | Target | Now |
|---|---|---|
| Past recalls flagged before the recall date (of detectable) | ≥ 50% | **35%** (160 of 457) ❌, 58% with `either` on the 21 Oct data (see below) |
| Median early-warning lead time | ≥ 3 months | **8.9 months** ✅ |
| Lead over NHTSA opening an investigation (median) | none | **5.3 months**, but over only 6 recalls that had an investigation (it was 11.1 on the 21 Oct data; one recall more or less moves it) |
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

Testing found and fixed four problems: numbers with nothing to cite, a planner that stopped early with a false reason (the guardrail stepped in on three of the five alerts), NHTSA investigations never being checked, and one brief advising owners to disable automatic braking. It also showed that the verifier checked whether a claim was supported, not whether its evidence was about the same failure (the VW ID.4 brief cited unwanted-braking bulletins for unwanted acceleration); the relevance check now fixes that.

**Agent evaluation (4 Dec 2026, `scripts/evaluate_agents.py`, shown on the *Evaluation* page).** Results are in `app/eval_results.json`.

| Question | How it was measured | Result |
|---|---|---|
| Are published claims true? | An independent, stronger model (`gpt-6.2-astra`) re-read every published claim with the evidence it cites | **99%** supported (35 briefs, 181 claims), was 51% before the relevance check |
| Are the cited records on-topic? | Same judge: is every cited recall, bulletin or investigation about the alert's failure? | **100%** on-topic, was 44% |
| Does the verifier catch mistakes? | 30 real claims altered on purpose (a wrong number, an invented recall, an off-topic record), mixed with unaltered controls | **100%** caught by both verifiers; the OpenAI verifier wrongly rejected 6% of correct claims (one mileage claim, since fixed) |
| Does the Investigator find the recall that followed? | 8 alerts NHTSA later recalled, investigated without telling the agent which recall | Found **8 of 8** and cited 5. It was 2 of 8 (2 cited) before the `vehicle_recalls` tool, then 5 of 8 (4 cited) with it, before the candidate list was widened |
| What does it cost? | All investigations in the run log | `gpt-6.2-sol`: $0.11 and 77 s median, 8.4 tool calls, guardrail never needed; free models: $0, 65 s, guardrail in 54% of runs |

Model years: the Investigator names the binomial test's years, so it scores the same (precision 0.81, recall 0.51 on the 8 recalled alerts, against 0.40 / 0.96 for the whole year span). The three recalls the earlier round missed were hidden by the tool's settings: owners describe symptoms ("stalls") while those recalls name the internal cause (connecting-rod bearings, piston oil rings), so they scored 0.27–0.34 and ranked 4th–7th, below a 0.30 cut-off and outside 5 candidates. With 10 candidates down to 0.25, all 8 were found. Of the three found but not cited, two claims about the right recall were rejected because the verifier wasn't shown a recall's model years and models (fixed since: the Ram 2500 claim now passes, the Tucson claim is still rejected for not citing the complaints that report stalling), and for the Kia Soul the writer chose an older Kia recall for other years.

**Known limitations.** Clusters are built on the full history, so cluster membership uses some post-recall information. The spike test itself is strictly causal. Clusters cover about 27% of complaints; the rest is HDBSCAN noise.

### Research paper implementation: ESV26-289

Paper: Jones, Kempegowda, Krivo and Ng, *A Check Engine Light for the Automotive Industry: Detecting Automotive Failures from Consumer Complaints and Online Forums*, NHTSA ESV ([ESV26-289](https://static.nhtsa.gov/esv/pdf/ESV/Proceedings/28/ESV26-289.pdf)).

What we took from it:
* **The D/P indicator** (`detection/indicator.py`). For each vehicle line and component, the vehicle's share of its own complaints is compared with the rest of the fleet's share using Cohen's h, scaled by ln(trailing-year count), and mapped to P in (-1, 1). An alert needs the paper's sustained-elevation test: the 6-month mean of 0.5(P+1) above 0.65 at 99% confidence, with more than 3 complaints in the trailing year. Flags under 12 months apart merge into events. The original Poisson test only compares a cluster with its own past; the indicator compares the vehicle with the rest of the fleet, so a best-seller is not flagged just for selling a lot.
* **The binomial model-year test** (`detection/model_years.py`): the affected model years of each alert.

Choices the paper leaves open, and ours: monthly instead of daily windows (6 months for 180 days); the vehicle's own complaint share; Cohen's h as the effect size for proportions; natural log; the vehicle left out of its own baseline.

A, B and C run as SQL inside Snowflake (`ML.VEHICLE_COMPONENT_INDICATOR`, `ML.INDICATOR_EVENTS`, `ML.CLUSTER_MODEL_YEARS`). Snowflake has no normal or t distribution functions, so Phi uses the Abramowitz & Stegun 26.2.17 approximation (error < 7.5e-8) and the 6-month t-test uses the exact closed form for 5 degrees of freedom; the binomial tail is summed exactly from a log-factorial table. Against the pandas reference implementation, all 520,629 indicator rows, 2,518 events and 12,871 model-year rows agree on every flag.

Before vs after, same clusters, recalls and back-test window, on the 21 Oct data (`python -m vroomcheck.detection.compare`):

| Detector | Flagged early (of 440) | Median lead | EMERGING alerts | Alert months per 1,000 | Alerts then recalled | Detect step |
|---|---|---|---|---|---|---|
| `poisson` (before) | 153 (34.8%) | 9.0 mo | 108 | 17.2 | 10.5% | 17.7 s |
| `paper` | 194 (44.1%) | 20.2 mo | 433 | 204.2 | 10.0% | 15.2 s |
| `combined` (both) | 59 (13.4%) | 11.5 mo | 43 | 6.5 | 11.7% | 17.3 s |
| `either` | 254 (57.7%) | 17.2 mo | 485 | 214.9 | 10.4% | 15.1 s |

The table is stored in `ML.DETECTOR_COMPARISON`, and the original detector's results are kept as a zero-copy clone in `ML_BEFORE`, so the "before" stays reproducible. Detect-step times are on the X-Small warehouse. The indicator itself takes 6.1 s in Snowflake SQL for the whole fleet. It finds more recalls in advance, but it flags vehicle-component pairs that stay elevated for years, so it raises about 12 times as many alert months without improving the share of alerts followed by a recall. Requiring both signals has the reverse trade-off. `poisson` stays the default; `either` is the choice if catching more recalls matters more than review workload.

Affected model years against the years each matched recall covers (663 recalled clusters, 21 Oct data):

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
* Return more recall candidates (8–10) and let the planner compare their causes with the complaints, for the recalls still missed.
* Show the newest *approved* brief as the published one when a newer draft is waiting, and let the Supervisor skip approved alerts until new complaints arrive.
* Hosting the dashboard (CI and CD for the warehouse models and the Airflow image are in place; see *Continuous deployment* below).

## 7. How to run

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
# optional GPU: .venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
cp .env.example .env            # add GROQ_API_KEY for LLM briefs; OPENAI_API_KEY, GEMINI_API_KEY and PINECONE_API_KEY are optional
.venv/Scripts/python scripts/run_pipeline.py              # full pipeline, ~25 min on GPU (no agent runs unless VC_AUTO_SUPERVISE=1)
.venv/Scripts/python scripts/run_pipeline.py --from detect # re-score only
.venv/Scripts/python scripts/run_pipeline.py --only supervise   # does nothing unless VC_AUTO_SUPERVISE=1: investigations start from the site
.venv/Scripts/streamlit run app/streamlit_app.py --server.fileWatcherType auto           # dashboard at http://localhost:8501
.venv/Scripts/streamlit run app/streamlit_app_v2.py --server.port 8502 --server.fileWatcherType auto   # redesigned dashboard at http://localhost:8502
.venv/Scripts/python -m vroomcheck.agents.supervisor --dry-run   # which alerts the Supervisor would investigate next
.venv/Scripts/python scripts/evaluate_agents.py --no-new-runs   # re-score the agents from saved runs (judge calls cost OpenAI credit)
.venv/Scripts/python -m pytest -q tests                    # unit tests
.venv/Scripts/python scripts/sync_pinecone.py --check     # compare Pinecone with Snowflake (the pipeline syncs new vectors itself)
```

Without `PINECONE_API_KEY`, semantic search uses Snowflake's `VECTOR_COSINE_SIMILARITY` instead, with the same results. Without `OPENAI_API_KEY`, the agents use the free Groq and Gemini models. Each teammate uses their own API keys; keys stay in `.env`, which git ignores.

On macOS or Linux, use `.venv/bin/` in place of `.venv/Scripts/` (for example `.venv/bin/streamlit run app/streamlit_app.py`).

`.streamlit/config.toml` turns off Streamlit's file watcher for the hosted dashboard: after the first search it would import every `transformers` module (about 230 MB) just to check their file paths. `--server.fileWatcherType auto` in the commands above turns it back on locally, so the dashboard still reloads when you save a file. Without the flag, restart Streamlit after editing code. Hosting on Streamlit Community Cloud: [docs/DEPLOY_STREAMLIT_CLOUD.md](docs/DEPLOY_STREAMLIT_CLOUD.md).

**Setting up Snowflake.** In a new Snowflake account, run [docs/Vroomcheck_New_Account_Setup.sql](docs/Vroomcheck_New_Account_Setup.sql) in a Snowsight worksheet as ACCOUNTADMIN. It creates the X-Small warehouse `VROOMCHECK_WH` (auto-suspend after 60 s), the `VROOMCHECK` database, the `TRANSFORMER` role, the `RAW` schema, the key-pair service user `VROOMCHECK_DBT`, the read-only agent role `VROOMCHECK_READER`, and the agent tables `ML.AGENT_RUNS` and `ML.BRIEF_REVIEWS`. Then set these in `.env`:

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

The MCP server is registered in [.mcp.json](.mcp.json), which runs `python mcp_server/launch.py`: the launcher finds the project's virtualenv on macOS, Linux or Windows and starts `python -m mcp_server.server` with it (you can also run that directly). Its tools:
* `list_emerging_defects`
* `get_defect_brief`
* `check_vin`
* `similar_past_recalls`
* `backtest_summary`
* `search_complaints`
* `ask_vroomcheck`: a plain-English question answered with one guarded, read-only SQL query; returns the answer, status, SQL, columns, up to 50 rows, attempts and run ID
* `review_queue`: AI briefs waiting for an analyst's review
* `evaluation_summary`: the headline numbers from the last agent evaluation (`app/eval_results.json`)

**Daily pipeline in Airflow.** With Docker running:

```bash
cd airflow && docker compose up --build -d     # first build takes several minutes; then http://localhost:8080 (admin / admin)
```

The DAG starts **paused**, so nothing runs until you switch it on. Turn on the `vroomcheck_daily` DAG in the Airflow UI; it then runs every day at 06:00 UTC while Docker is running (if the computer was off, the missed run starts once it is back). Use *Trigger DAG* for a run now. The container reads the project's `.env`, with three differences:
* the Snowflake private key folder is mounted read-only from `~/.ssh/snowflake` (set `VC_SNOWFLAKE_KEY_DIR` and `VC_SNOWFLAKE_KEY_FILE` in `airflow/.env` if yours is elsewhere, for example on Windows)
* **The agents don't run on a schedule**: the `supervise` task does nothing unless `VC_AUTO_SUPERVISE=1` is set in `airflow/.env`, so investigations happen only when someone clicks Run or the Supervisor button
* **OpenAI is off**, so even with `VC_AUTO_SUPERVISE=1` a scheduled run never spends OpenAI credit: the Supervisor's investigations use the free Groq and Gemini models (set `VC_AIRFLOW_OPENAI_API_KEY` in `airflow/.env` to allow it)
* the project's packages live in their own virtualenv inside the image, so they can't break Airflow's dependencies

Each run brings in the complaints, recalls, bulletins and investigations NHTSA published since the last one (NHTSA's files trail by a day or two), re-clusters with stable IDs and re-scores the alerts. It investigates nothing unless `VC_AUTO_SUPERVISE=1`; then it sends at most 5 new investigations a day to the Review queue.

**Continuous deployment (CD).** CI ([`ci.yml`](.github/workflows/ci.yml)) checks every push: lint, the unit tests and a `dbt parse`. Two CD workflows then ship what reaches `main`:

| Workflow | On a merge into `main` | On a push to `Ethan` | Needs |
|---|---|---|---|
| [`cd-dbt.yml`](.github/workflows/cd-dbt.yml) (when files under `dbt/` change) | `dbt build --target snowflake`: seeds, the 18 models and the 64 tests, in Snowflake | `dbt debug` and `dbt compile` only: checks the login and the SQL, builds nothing | Three repository secrets (below) |
| [`cd-images.yml`](.github/workflows/cd-images.yml) (when the Airflow image's files change) | Builds the Airflow image and pushes it to `ghcr.io/<owner>/vroomcheck-airflow` (`latest` and the commit) | Builds it only, to check it still builds | Nothing: GitHub's built-in token |

Both also have a *Run workflow* button on `main`. Snowflake deploys run one at a time, so two quick merges never rebuild the same tables in parallel. `cd-dbt.yml` rebuilds the models, not the ML layer: clusters and alerts catch up at the next pipeline run.

To switch on the dbt deploy, the repository owner adds three secrets under *Settings → Secrets and variables → Actions*: `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER` and `SNOWFLAKE_PRIVATE_KEY` (the whole private key file, including the BEGIN and END lines). Until then the workflow skips its steps with a notice instead of failing. Use a key made only for CD, never a teammate's own key: the owner generates it and keeps the private half in GitHub, and a Snowflake admin registers the public half on a CD user, for example:

```sql
-- in Snowsight, as ACCOUNTADMIN: a login used only by GitHub Actions
CREATE USER IF NOT EXISTS VROOMCHECK_CD TYPE = SERVICE DEFAULT_ROLE = TRANSFORMER DEFAULT_WAREHOUSE = VROOMCHECK_WH
  RSA_PUBLIC_KEY = '<public key, without the BEGIN/END lines>';
GRANT ROLE TRANSFORMER TO USER VROOMCHECK_CD;
```

```bash
openssl genrsa 2048 | openssl pkcs8 -topk8 -nocrypt -out cd_key.p8   # private half: paste into the secret, then delete the file
openssl rsa -in cd_key.p8 -pubout -out cd_key.pub                      # public half: goes into the SQL above
```

Step timings on an RTX 3060 laptop:

| Step | Time |
|---|---|
| Download | ~2 min |
| Raw load | ~50 s |
| dbt (seed, run, test) | ~1.5 min |
| Embed | ~10 min |
| Cluster | ~4 min |
| Detect, back-test and briefs | ~1.5 min |

## 8. Demo script (≈12 min)

1. **Data**: open *Data & pipeline* and show the row counts by layer and the DQ gate. In Snowsight, show the `VROOMCHECK` database (RAW, MARTS, ML) and one raw narrative.
2. **Model**: walk through [docs/data_model.md](docs/data_model.md) and the dbt lineage (`dbt docs generate && dbt docs serve` in `dbt/vroomcheck`).
3. **Pipeline**: show the `vroomcheck_daily` DAG's task graph in the Airflow UI (or [airflow/dags/vroomcheck_dag.py](airflow/dags/vroomcheck_dag.py)) and the last run's green tasks, then run `scripts/run_pipeline.py --from detect` live.
4. **Detect**: open *Emerging defects* and pick the Jeep Wrangler cluster. Show the spike chart, the representative complaints and the similar past recalls.
5. **Explain**: open *Agent Console* (v2: *Agents → Agent Console*) and press *⭐ Replay the demo run* (the VW ID.4 investigation, replayed from `app/demo_run.json`, so it spends no tokens and needs no LLM). It's the 4 Dec run on `gpt-6.2-sol`: walk through how the Investigator chose its 7 tools and why, then the verifier sending the first draft back (one claim had a "200-mile" detail the complaint doesn't contain), the re-plan, and the redraft with all 6 claims verified; open a citation to show the real complaint, or `F-MODEL-YEARS` for the model-year test. If time allows, run the *Quick brief* live for comparison.
6. **Approve**: open *Review queue*, show the Supervisor's ranking (safety tier first), then approve one brief and reject or send back another with a comment.
7. **Evaluate**: open *Evaluation*: 99% of published claims supported and 100% on-topic, every planted mistake caught, and the recall that followed found for 8 of 8 alerts (up from 2, then 5).
8. **Check a vehicle**: enter a VIN.
9. **Prove it**: open *Back-test*, show the lead-time histogram and pick a recall to see its alert timeline. Then run the before vs after queries live in Snowsight from [docs/Vroomcheck_Demo_Worksheet.sql](docs/Vroomcheck_Demo_Worksheet.sql) (model years, a merged event, the four-detector back-test, the overlap and the alert workload).
10. **Integration**: call the MCP tools from any MCP-compatible client, e.g. `check_vin`, or `get_defect_brief` to show a brief with its approval status.

## Repository layout

```
vroomcheck/       python package: config, db, ingestion/, detection/, agents/, services/, evaluation/
dbt/vroomcheck/   dbt project: staging, marts, seeds (component ontology, vehicle scope, name aliases), tests, macros
airflow/          DAG + docker-compose
mcp_server/       MCP server
app/              Streamlit dashboards: streamlit_app.py (9 views) and streamlit_app_v2.py (redesign); demo_run.json, eval_results.json
scripts/          local pipeline runner, Pinecone sync, Snowflake migration, demo-run saver, agent evaluation,
                  Ask Vroomcheck answer check and scoring
tests/            unit tests (spike causality, stable cluster IDs, ESV26-289 indicator and model years, verifier guardrail, cleaning,
                  LLM fallback, agent tools, the Investigator loop and guardrails, Supervisor ranking, approval step,
                  evaluation scoring, Ask Vroomcheck guardrails and test questions, vector store, run log, Snowflake reconnects)
docs/             data model, NHTSA field layouts, architecture diagrams, Snowflake setup and demo SQL,
                  presentation deck (v3) and speaker guides
```
