# 🚗 Vroomcheck

### AI Early-Warning System for Vehicle Safety Recalls

[![CI](https://github.com/AkshitVerma-AV/vroomcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/AkshitVerma-AV/vroomcheck/actions/workflows/ci.yml)
[![Live app](https://img.shields.io/badge/Live_app-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://vroomcheck-aer.streamlit.app/?p=home)

> **"Can we detect emerging vehicle safety defects in public owner complaints early enough to act before a recall, with every alert traceable to evidence?"**

Car owners report problems to NHTSA every day, usually months before a manufacturer issues a recall. Vroomcheck reads those complaints, groups them into recurring failures for each vehicle, and flags the ones that are rising faster than normal. For each flagged pattern, AI agents investigate the evidence and write a short brief, a verifier rejects any claim the evidence doesn't support, and an analyst approves the brief before it is published.

**Statistics detect · AI explains · a verifier checks every claim · a human approves.**

---

## 🌐 Live Demo

**[vroomcheck-aer.streamlit.app](https://vroomcheck-aer.streamlit.app/?p=home)**

| Page | What you can do |
|---|---|
| 🏠 Overview | See the headline numbers and the alerts that need attention first |
| 🚘 Vehicles | Open any make and model: its complaint patterns, alerts and recalls |
| 🔑 VIN check | Enter a VIN to see open recalls and known problem patterns for that exact vehicle |
| 🔎 Search | Describe a problem in plain words and find similar owner complaints |
| 🤖 Agents | Review AI briefs, replay an investigation step by step, and see the evaluation |
| 💬 Ask | Ask a question about the data in plain English |

> The app is hosted on Streamlit Community Cloud. If it has been idle, it shows a "wake up" button and takes about a minute to start.

---

## 👥 Submission By

**Group 5** · DAMG 6300: Generative AI with LLMs in Data Engineering · Fall 2026

| Name |
|---|
| Ethan Gomes |
| Akshit Verma |
| Rudrang Gade |

---

## ✨ Key Features

### 🤖 AI agents (LangGraph)

| Agent | What it does |
|---|---|
| 🧭 **Supervisor** | Ranks new alerts (deaths, fires and injuries first), writes a note on what to look at, and sends up to 5 a day to the Investigator |
| 🔍 **Defect Investigator** | Plans its own investigation: picks from 8 read-only tools, reads each result, decides the next step, then writes a cited brief |
| ✅ **Verifier** | Rejects any claim whose evidence is missing, wrong or about a different failure; rejected claims go back for more evidence |
| ⚡ **Quick Brief** | A fixed, one-pass version: signal → retrieval → drafting → verification, in about 20 seconds |
| 💬 **Ask Vroomcheck** | Answers plain-English questions with one guarded, read-only SQL query |
| 👤 **Human Review** | An analyst approves, rejects, or sends a brief back with a comment, which starts a new investigation |

### 🧩 Platform

* 📥 **Daily data pipeline**: Apache Airflow downloads the new NHTSA files every morning, loads them, checks their quality and rebuilds everything downstream.
* ❄️ **Snowflake warehouse**: medallion layers (RAW → STAGING → MARTS → ML) built with dbt and protected by 64 dbt tests and a 19-check quality gate.
* 📈 **Defect detection**: complaint embeddings, clusters per vehicle line, a spike test that adjusts for fleet growth, and the fleet-wide indicator from NHTSA research paper ESV26-289.
* 🎯 **Recall matching and back-test**: every alert is checked against later recalls to measure how early it would have warned.
* 🌲 **Semantic search**: Pinecone returns similar complaints and past recalls in under 0.1 s, with Snowflake as the fallback.
* 🔌 **MCP server**: 9 tools let Claude and other AI assistants query alerts, briefs, VINs and the data.
* 🛡️ **Guardrails and audit**: agents use a read-only database role, every claim cites a real record, and every agent step is logged.
* 🚀 **CI/CD**: every push is linted and tested; merges to main rebuild the dbt models in Snowflake and publish the Airflow image.

---

## 🏗️ System Architecture

![Vroomcheck system architecture: users reach the Streamlit dashboard, which calls the vroomcheck Python package (shared services, LangGraph agents with the Supervisor, Investigator and Quick brief graphs, detection, recall matching, human review and evaluation). Apache Airflow runs the daily pipeline on the right; the MCP server for Claude Code and the CI/CD workflows are on the left. The application reads and writes the Snowflake data layer and Pinecone, and calls NHTSA, OpenAI, Groq, Gemini and Hugging Face](docs/Vroomcheck_System_Architecture.png)

People use the Streamlit dashboard; AI assistants use the MCP server. Both call the same Python package, which holds the detection logic and the agents. Airflow runs the daily pipeline, Snowflake stores everything, and the LLM providers are tried in order: OpenAI first, then Groq and Gemini as backups.

---

## 🗄️ Data Architecture

![Vroomcheck data architecture: NHTSA bulk files land on disk, are loaded into Snowflake RAW and checked by a 19-check quality gate, dbt builds STAGING, REF and the MARTS star schema, Python ML writes the ML schema, vectors sync to Pinecone, and the dashboard, agents, Ask Vroomcheck, MCP server, Snowsight and VIN check read the result](docs/Vroomcheck_Data_Architecture.png)

| Layer | What it holds | Size |
|---|---|---|
| 🥉 **RAW** | The four NHTSA datasets exactly as published: 1.13 M complaints, 249 K recalls, 155 K investigations, 5.37 M service bulletins | 382 MB |
| 🥈 **STAGING + REF** | Cleaned, typed views, plus business rules kept as seed tables (name aliases, component groups) | views |
| 🥇 **MARTS** | A star schema for passenger vehicles from model year 2015: 379,497 complaints, 5,460 recalls, 18,847 vehicles | 216 MB |
| 🧠 **ML** | Embeddings, clusters, alerts, back-test results, AI briefs, agent run logs and analyst reviews | 559 MB |
| 🌲 **Pinecone** | 359,006 complaint and 5,461 recall vectors for fast semantic search | — |

NHTSA data up to 2 Dec 2026, loaded by the daily pipeline on 4 Dec 2026.

<details>
<summary>📐 Data flow diagram and data model</summary>

![Vroomcheck level-1 data flow diagram: outside sources, the daily batch processes, the data stores and the on-demand processes, with every arrow labelled by the data it carries](docs/Vroomcheck_Data_Flow.png)

![Vroomcheck data model: a star schema of four fact tables (complaints, recalls, investigations, service bulletins) joined through six bridge tables to the conformed dim_vehicle, plus dim_component and dim_date](docs/Vroomcheck_Data_Model.png)

Full ER diagrams: [docs/data_model.md](docs/data_model.md)

</details>

---

## 📁 File System

```
vroomcheck/
├── app/                 Streamlit dashboards (streamlit_app_v2.py is the main one), Ask chat, loading screen
├── vroomcheck/          Python package
│   ├── ingestion/       download, raw load, 19-check quality gate
│   ├── detection/       embeddings, clustering, spike test, ESV26-289 indicator, model years, back-test
│   ├── agents/          Supervisor, Investigator, Quick brief, verifier, Ask Vroomcheck, review, tools, LLM router
│   ├── services/        queries for the dashboard, Pinecone vector store
│   └── evaluation/      agent evaluation
├── dbt/vroomcheck/      dbt project: staging, marts, seeds, tests
├── airflow/             daily DAG and Docker setup
├── mcp_server/          MCP server (9 tools)
├── scripts/             pipeline runner, Pinecone sync, agent evaluation, data snapshot
├── tests/               180 unit tests
├── docs/                diagrams, data model, Snowflake setup and demo SQL
└── .github/workflows/   CI, CD for dbt, CD for the Airflow image
```

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| 📥 Ingestion & orchestration | Python, Apache Airflow (Docker) |
| ❄️ Warehouse | Snowflake (DuckDB only for offline dbt development) |
| 🔄 Transformation | dbt Core 1.12 |
| 📈 Detection | sentence-transformers (all-MiniLM-L6-v2), scikit-learn HDBSCAN, SciPy |
| 🌲 Vector search | Pinecone |
| 🤖 Agents | LangGraph, sqlglot (query guardrails) |
| 🧠 LLMs | OpenAI gpt-6.2-sol (main), Groq gpt-oss-120b / 20b and Google Gemini (backups) |
| 🖥️ Interface | Streamlit, Plotly |
| 🔌 Integration | Model Context Protocol (MCP) server |
| 🚀 CI/CD | GitHub Actions, GitHub Container Registry |

---

## 📊 Results

### Early warning

| Question | Result |
|---|---|
| How many unrecalled problem patterns are emerging now? | **92** emerging alerts (654 already recalled, 1,057 being watched) |
| How many past recalls would have been flagged in advance? | **35%** (160 of 457 detectable recalls) |
| How early? | **8.9 months** median before the recall |
| Is the right past recall found for a pattern? | Top match for **46%** of labelled clusters (27% before re-ranking) |
| Do VIN check recalls match NHTSA's own API? | **Yes**, exactly in every spot check |

### AI agents

| Question | Result |
|---|---|
| Are published claims supported by their evidence? | **99%** of 181 claims, judged by a stronger independent model (was 51%) |
| Is the cited evidence about the same failure? | **100%** on-topic (was 44%) |
| Does the verifier catch planted mistakes? | **100%** of wrong numbers, invented recalls and off-topic records |
| Does the Investigator find the recall that actually followed? | **8 of 8** alerts, without being told which recall (was 2 of 8) |
| What does an investigation cost? | **$0.11** and 77 s with OpenAI; free with Groq and Gemini |

### Comparing detectors (NHTSA paper ESV26-289)

We implemented the paper's fleet-wide indicator in Snowflake SQL and compared it with our spike test on the same recalls (21 Oct data):

| Detector | Recalls flagged early | Median lead | Alerts raised |
|---|---|---|---|
| Spike test (default) | 34.8% | 9.0 months | 108 |
| Paper indicator | 44.1% | 20.2 months | 433 |
| Either signal | 57.7% | 17.2 months | 485 |

The paper's indicator catches more recalls but raises four times as many alerts for analysts to review, so the spike test stays the default.

**Limitations:** clusters are built on the full complaint history, and about 27% of complaints fall into a cluster; the rest is noise.

---

## 🔎 Examples

### Investigations by the Defect Investigator

| Vehicle | Risk | What the agent found |
|---|---|---|
| Toyota Tacoma | 🔴 High | Interior door handles break and can trap the driver; model year 2025 has 49 complaints against 5.3 expected |
| VW ID.4 | 🔴 High | Unintended acceleration while parking: 75 crashes and 45 injuries; a similar Hyundai recall exists |
| Honda Prologue | 🔴 High | Phantom automatic braking; model year 2024 elevated; a similar Mazda recall exists |
| Jeep Wrangler 4xe | 🟠 Medium | Power loss that began after Jeep's own software recall |
| Hyundai Santa Fe Hybrid | 🟠 Medium | Loss of propulsion at highway speed; similar Honda and Toyota recalls |

Each brief cites the exact complaints, recalls and bulletins behind every claim. Open **Agents → Investigations** in the app to replay the VW ID.4 investigation step by step.

### Questions for Ask Vroomcheck

* "How many EMERGING alerts are there?"
* "How many complaints report a fire for the 2021 Ford Explorer?"
* "How many complaints were received about the 2023 Tesla Model Y?"

### VIN check

Enter a VIN on the **VIN check** page. Vroomcheck decodes it with NHTSA's vPIC service and lists the vehicle's recalls and any emerging problem patterns. Spot checks matched NHTSA exactly: 2021 Jeep Wrangler 15/15, 2020 Tesla Model Y 24/24, 2020 Ford F-150 11/11.

### MCP tools for AI assistants

Ask Claude Code, for example: *"Use Vroomcheck to list the top emerging defects for Ford"* (`list_emerging_defects`) or *"Get the approved brief for this alert"* (`get_defect_brief`).

---

## 🎬 Demo Script (≈12 min)

Page names are from the main dashboard (`app/streamlit_app.py`); the v2 equivalent is in brackets where it differs.

| # | Step | What to show |
|---|---|---|
| 1 | 📦 **Data** | *Data & pipeline*: row counts by layer and the quality gate. In Snowsight, the `VROOMCHECK` database (RAW, MARTS, ML) and one raw complaint narrative |
| 2 | 🧱 **Model** | [docs/data_model.md](docs/data_model.md) and the dbt lineage (`dbt docs generate && dbt docs serve` in `dbt/vroomcheck`) |
| 3 | 🔁 **Pipeline** | The `vroomcheck_daily` task graph and its last green run in the Airflow UI, then `scripts/run_pipeline.py --from detect` live |
| 4 | 📈 **Detect** | *Emerging defects* → the Jeep Wrangler cluster: spike chart, typical complaints and similar past recalls |
| 5 | 🔍 **Explain** | *Agent Console* (*Agents → Investigations*) → **⭐ Replay the demo run**: the VW ID.4 investigation, replayed from `app/demo_run.json` with no LLM calls. Walk through the 7 tools the Investigator chose, the verifier rejecting a "200-mile" detail the complaint doesn't contain, the re-plan, and the redraft with all 6 claims verified. Open a citation to show the real complaint |
| 6 | ✅ **Approve** | *Review queue* (*Agents → Review*): the Supervisor's ranking (safety tier first), then approve one brief and send another back with a comment |
| 7 | ⚖️ **Evaluate** | *Evaluation* (*Agents → Quality*): 99% of claims supported, 100% on-topic, every planted mistake caught, the later recall found for 8 of 8 alerts |
| 8 | 🔑 **Check a vehicle** | Enter a VIN on *Check a vehicle (VIN)* (*VIN check*) |
| 9 | 🎯 **Prove it** | *Back-test*: the lead-time histogram and one recall's alert timeline, then the before/after queries in Snowsight from [docs/Vroomcheck_Demo_Worksheet.sql](docs/Vroomcheck_Demo_Worksheet.sql) |
| 10 | 🔌 **Integrate** | Call the MCP tools from Claude Code, e.g. `check_vin`, or `get_defect_brief` to show a brief with its approval status |

---

## ▶️ How to Run

**1. Install** (Python 3.12 or later)

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows, use `.venv/Scripts/` in place of `.venv/bin/`.

**2. Add your keys to `.env`**: the Snowflake settings (below), `GROQ_API_KEY` for the agents, and optionally `OPENAI_API_KEY`, `GEMINI_API_KEY` and `PINECONE_API_KEY`. Without Pinecone, search uses Snowflake; without OpenAI, the agents use the free models. `.env` is never committed.

**3. Set up Snowflake** by running [docs/Vroomcheck_New_Account_Setup.sql](docs/Vroomcheck_New_Account_Setup.sql) in a Snowsight worksheet as ACCOUNTADMIN, then:

```bash
SNOWFLAKE_ACCOUNT=<orgname-accountname>
SNOWFLAKE_USER=VROOMCHECK_DBT
SNOWFLAKE_PRIVATE_KEY_PATH=<full path to rsa_key.p8>
SNOWFLAKE_ROLE=TRANSFORMER
SNOWFLAKE_WAREHOUSE=VROOMCHECK_WH
SNOWFLAKE_DATABASE=VROOMCHECK
```

**4. Build the data and open the dashboard**

```bash
.venv/bin/python scripts/run_pipeline.py                   # full pipeline (about 25 min with a GPU)
.venv/bin/streamlit run app/streamlit_app_v2.py            # dashboard at http://localhost:8501
```

**Other useful commands**

```bash
.venv/bin/python scripts/run_pipeline.py --from detect      # re-score alerts only
.venv/bin/python -m vroomcheck.agents.supervisor --top 3    # investigate the top 3 alerts
.venv/bin/python -m vroomcheck.agents.ask "How many EMERGING alerts are there?"
.venv/bin/python -m pytest -q tests                         # unit tests
.venv/bin/python scripts/fetch_data_snapshot.py             # download the data instead of rebuilding it (needs the GitHub CLI)
```

**Daily pipeline in Airflow** (needs Docker):

```bash
cd airflow && docker compose up --build -d                  # then http://localhost:8080 (admin / admin)
```

The `vroomcheck_daily` DAG starts paused; switch it on in the Airflow UI to run it every day at 06:00 UTC. Scheduled runs use only the free LLMs unless you allow OpenAI in `airflow/.env`.

**MCP server:** it is registered in [.mcp.json](.mcp.json), so Claude Code picks it up when you open the project.
