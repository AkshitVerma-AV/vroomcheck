# 🚗 Vroomcheck

### AI Early-Warning System for Vehicle Safety Recalls

[![CI](https://github.com/AkshitVerma-AV/vroomcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/AkshitVerma-AV/vroomcheck/actions/workflows/ci.yml)
[![Live app](https://img.shields.io/badge/Live_app-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://vroomcheck-aer.streamlit.app/?p=home)

> **"Can we detect emerging vehicle safety defects in public owner complaints early enough to act before a recall, with every alert traceable to evidence?"**

### 🧩 The problem

Every day, car owners file complaints with NHTSA, the US vehicle safety regulator: a door handle that snapped, a car that braked on its own, an engine that cut out on the highway. These reports often describe a defect **months or years before the manufacturer recalls the vehicle**. But there are over a million of them, written in free text, and a real pattern is easy to miss among thousands of one-off problems. Reading them by hand does not scale, and a keyword search misses owners who describe the same failure in different words.

### 💡 What Vroomcheck does

Vroomcheck turns that public complaint stream into a short, ranked list of **emerging safety defects that have not been recalled yet**, each with an evidence-backed explanation:

1. **Collect**: every day it downloads NHTSA's complaints, recalls, investigations and service bulletins into a Snowflake warehouse and checks their quality.
2. **Detect**: it groups complaints that describe the same failure on the same vehicle, then flags the groups whose complaint volume is rising much faster than that vehicle's usual level, after allowing for the vehicle line's overall growth.
3. **Explain**: when an analyst starts it from the site, AI agents investigate a flagged pattern as an analyst would: which model years are affected, how severe it is, whether a recall already exists, and whether other manufacturers recalled something similar. They write a brief where **every claim cites a real NHTSA record**.
4. **Check**: a verifier rejects any claim its evidence doesn't support, and a human analyst approves the brief before it is published.

### 👤 Who it is for

* **Safety analysts** at a regulator, manufacturer or insurer, who need to know which problems to look at first and why.
* **Car owners**, who can check their own vehicle by VIN for recalls and known problem patterns.
* **AI assistants** such as Claude, which can query alerts, briefs and the data through an MCP server.

### ✅ Why it can be trusted

The detector was **back-tested on past recalls**: it flagged 35% of detectable recalls in advance, a median of **8.9 months early**. An independent model judged **99% of published claims** supported by their evidence, and the verifier caught **every planted mistake**.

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

> The dashboard is hosted on Streamlit Community Cloud and gets its data from the Vroomcheck API on Render's free plan. If either has been idle, the first page takes about a minute: Streamlit shows a "wake up" button, and the API wakes up on its first request.

---

## 🎞️ See it in action

Short recordings of the live dashboard, in the order you would use it. Each one shows the real app running on the real data (NHTSA data to 2 Dec 2026).

### 🏠 Overview: where the story starts
The page opens with a short loading screen (a car with exhaust smoke) whenever data is being fetched. Then the headline: **379k complaints analysed, 92 patterns rising with no recall yet, and a typical head start of about 9 months** before a recall. Below it, the highest-priority emerging patterns, ranked by recent growth and harm.

![Overview: loading screen, headline numbers and the emerging patterns](docs/gifs/overview.gif)

### 🎯 Proof: would it have worked?
**See the proof** opens the back-test on the same page: the past recalls Vroomcheck would have flagged before they happened, and how early. Switch between the three detectors to see the trade-off between catching more recalls and raising more alerts: **Balanced** (the default), **Sensitive** and **Fleet-normalised**.

![Proof: the back-test and the three detector modes](docs/gifs/proof.gif)

### 🚘 Vehicles: every make and model, flagged or not
Filter the list, open any vehicle and see its complaints over time with the markers for Vroomcheck's alert, an NHTSA investigation and a recall. Scroll the chart to zoom, drag to pan, and use **Only issues we flagged before a recall** to focus on the failures that were later recalled. Further down, each complaint pattern has its evidence.

![Vehicles: filter, open a vehicle, explore the timeline](docs/gifs/vehicles.gif)

### 🔑 VIN check: one exact car
Type a VIN and the app decodes it with NHTSA's vPIC service, lists the recalls issued for that model year and shows complaint patterns that have no recall yet.

![VIN check: decode a VIN, then its recalls and patterns](docs/gifs/vin.gif)

### 🔎 Search: describe the problem in your own words
Write what went wrong the way an owner would. Search matches the **meaning**, not keywords, and returns the closest complaints, which vehicles they come from and which component owners blame.

![Search: a plain-English description finds matching complaints](docs/gifs/search.gif)

### 🤖 Agents: from alert to approved brief
The **Review** page lists briefs by decision (waiting, approved, rejected), each with its verified claims. **Investigations** shows the Supervisor's ranking of what to investigate next and can replay a saved investigation step by step (here the VW ID.4: tools called, claims verified, revisions after the checker). **Quality** shows the evaluation: claims backed by their evidence, on-topic citations, planted mistakes caught, and later recalls found.

![Agents: review queue, investigation replay and quality results](docs/gifs/agents.gif)

### 💬 Ask: questions in plain English
The **Ask** bubble is on every page. It turns a question into one guarded, read-only query. Earlier questions from the team can be replayed from the run log without calling the model again.

![Ask: the chat panel and a replayed answer](docs/gifs/ask.gif)

> The pipeline, warehouse and agents run behind the dashboard, so they have no screen of their own: see the [Demo Script](#-demo-script-12-min) for what to show there.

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

### 🤖 AI Agents (LangGraph)

#### 🧭 Supervisor agent
* Ranks every new alert with fixed rules, so a serious one is never skipped: **safety tier first** (deaths, fires, or 5+ injuries or crashes), then a priority score built from complaint volume, spike strength, harm rate and component severity.
* Skips alerts that already have a brief from the last 7 days and sends the **top 3 per run** to the Investigator.
* Runs **only when someone clicks *Run the Supervisor*** in the site, never on a schedule, so no LLM money is spent unless a person asks for it.
* For each chosen alert, an LLM writes a short note on why it matters now and what to check first; the Investigator receives it as guidance.

#### 🔍 Defect Investigator agent
* **Plans its own investigation** instead of following a fixed script: it reads the alert and the most typical complaints, then picks one of 8 read-only tools, reads the result and decides the next step, giving a reason each time.
* Works through the questions an analyst would ask: affected model years, severity and injuries, whether this vehicle already has a recall for the failure, similar recalls from other makers, NHTSA investigations, service bulletins and the complaint trend.
* Writes a brief with the failing component, affected model years, risk level and recommended actions. If the verifier rejects claims, it **gathers more evidence and redrafts**.
* Has hard limits (8 tool calls, 40K tokens, 4 minutes per run) and a guardrail that stops it from finishing before the basic checks are done.

#### ✅ Verifier agent
* Checks **every claim and the summary** against the records it cites: the IDs must exist, and an LLM judge must agree the record supports the claim, including its dates, status, mileage, crash, fire and injury details.
* Rejects evidence that is **about a different failure**, even when the wording matches. It caught a VW ID.4 brief citing *unwanted braking* bulletins for an *unwanted acceleration* defect.
* If more than 30% of claims are rejected, the brief goes back for a redraft with the reasons; only verified claims are ever published.

#### ⚡ Quick Brief agent
* A fixed, one-pass pipeline for a fast answer: **signal → retrieval → drafting → verification**, in about 15–30 seconds.
* Retrieval is RAG: it asks Pinecone for the most similar past recalls from any manufacturer, then reads the full records from Snowflake, plus the vehicle's own recalls, bulletins and investigations.
* Every claim cites a typed record ID (`C-` complaint, `R-` recall, `T-` bulletin, `I-` investigation). Without an API key, it falls back to a template and the verifier still runs.

#### 💬 Ask Vroomcheck agent
* Answers plain-English questions about the data, for example *"How many fire complaints are there for the 2021 Ford Explorer?"*, by writing **one read-only SQL query** and explaining the result.
* Every query passes guardrails parsed with `sqlglot`: exactly one `SELECT`, only the MARTS and ML tables, at most 200 rows. It runs on a read-only database role, so even a missed check could not change data.
* A failed query is retried with the error (up to 2 times); a question the data can't answer gets "no matching data", never a guess. It is tested on 25 questions with known answers.

#### 👤 Human Review
* An AI brief only counts as published once an analyst **approves** it. The analyst can also **reject** it (a reason is required) or **send it back** with a comment.
* Sending back runs the Investigator again with the comment as guidance, and the new brief returns to the review queue.
* Every decision is logged, so the chain Supervisor → Investigator → analyst → follow-up can be traced for any alert.

### 🧩 Platform Features

#### 📥 Daily data pipeline (Apache Airflow)
* The `vroomcheck_daily` DAG runs **12 tasks every day at 06:00 UTC** in Docker: download → load → quality gate → dbt → indicator → embed → cluster → Pinecone → model years → detect → back-test → Supervisor.
* The last task skips the Supervisor on the schedule: **AI investigations run only when someone starts them from the site**. Setting `VC_AUTO_SUPERVISE=1` turns scheduled investigations back on.
* Downloads are incremental: an ETag manifest means only files NHTSA republished are fetched again.
* Each task runs one step of `scripts/run_pipeline.py`, so a local run does exactly the same work.
* ✅ **Tested end to end on 4 Dec 2026**: all 12 tasks succeeded in about 28 minutes and brought in 8,547 new complaints and 55 recalls.

#### ❄️ Snowflake warehouse and dbt
* Medallion layers in one database: **RAW** (as published) → **STAGING** (cleaned views) → **MARTS** (star schema) → **ML** (detection and agent output).
* dbt builds 18 models and 5 seed tables of business rules, checked by **64 dbt tests**; a 19-check quality gate stops a bad load before dbt runs.
* Three roles separate duties: `TRANSFORMER` owns and writes the data, `VROOMCHECK_READER` is read-only for the agents and Ask, and `VROOMCHECK_APP_WRITER`, used by the hosted API, can also save briefs and review decisions. The X-Small warehouse suspends after 60 seconds idle.

#### 📈 Defect detection
* Complaint narratives are cleaned of call-centre boilerplate and embedded with **MiniLM** (384-dimensional vectors). The hosted API runs the same model with **ONNX Runtime**, which needs no PyTorch and fits in 512 MB; its vectors match the pipeline's to within about 0.0000001.
* **HDBSCAN** groups them into failure patterns for each vehicle line. Cluster IDs stay stable across re-runs, so briefs and reviews never point at a different failure.
* A causal **spike test** compares the last 3 months with a 12-month baseline, adjusted for how fast the vehicle line is growing, and gives each cluster a status: `EMERGING`, `RECALLED`, `WATCH` or `NON-DEFECT`.
* The fleet-wide indicator and model-year test from NHTSA research paper **ESV26-289** run as SQL inside Snowflake.

#### 🎯 Recall matching and back-test
* Each cluster is linked to recalls in two ways: **cited** (at least 20% of its complaints quote the campaign number) and **semantic** (text similarity, re-ranked by component and timing).
* The back-test replays history month by month and asks: for each recall, would Vroomcheck have raised an alert before the recall date, and how early?

#### 🌲 Semantic search (Pinecone)
* A serverless Pinecone index holds 359,006 complaint and 5,461 recall vectors, synced from Snowflake every day.
* On 20 test queries it returned the same top 10 as Snowflake's exact search, in a median **0.07 s instead of 0.56 s**. Snowflake stays the system of record and the automatic fallback.

#### 🔑 VIN check
* Decodes any VIN with NHTSA's vPIC service, then lists the vehicle's recalls from the warehouse and cross-checks them against NHTSA's live Recalls API.
* Also shows any emerging problem pattern for that make, model and year, before a recall exists.

#### 🔌 MCP server
* **9 tools** let Claude and other AI assistants use Vroomcheck directly: `list_emerging_defects`, `get_defect_brief`, `review_queue`, `check_vin`, `search_complaints`, `similar_past_recalls`, `ask_vroomcheck`, `backtest_summary` and `evaluation_summary`.
* `get_defect_brief` reports whether an analyst approved the brief. It only reads: it never starts an investigation. The server is registered in `.mcp.json` and starts with the project's own Python on macOS, Linux or Windows.

#### 🧠 LLM routing
* Each agent role (plan, draft, verify) has its own ordered model list: **OpenAI gpt-6.2-sol** first, then the free **Groq gpt-oss** and **Google Gemini** models.
* On a rate limit, error or malformed answer, the router retries or moves to the next model, so an investigation does not fail because one provider is busy. If every provider fails (for example, all have hit their usage limit), the agents finish the brief from a template and the site says the AI service is unavailable. Token prices are recorded, so every run's cost is known.

#### 🛡️ Guardrails and audit
* Agents can read but never change warehouse data; every claim in a brief cites a record the verifier checks, including the numbers.
* Every agent step (model or tool, tokens, time, status) is logged to `ML.AGENT_RUNS`, and the dashboard can **replay any run step by step**.
* Recommendations are kept regulator-style; a final check removes any advice telling owners to disable a safety system.

#### ⚙️ FastAPI backend (Render)
* The hosted dashboard gets everything through a **FastAPI** web layer (`api/`) instead of connecting to Snowflake itself, so the database and LLM keys live only on the server.
* **30 endpoints**: the data pages (`/overview`, `/vehicles`, `/alerts`, `/vin/{vin}`, `/search`), Ask (`/ask`), investigations and the Supervisor (`/investigations`, `/supervisor/runs`) and review decisions (`/reviews`). Every call needs an `X-API-Key`; only `/health` is open. Interactive docs are at `/docs`.
* Investigations run as **background jobs**: the call returns a job ID at once and the dashboard follows `/jobs/{id}`. Two can run at the same time, and a second *Run* on an alert that is already being investigated joins that run and shows its result instead of starting a duplicate.
* Hosted on **Render's free plan** (512 MB, no credit card) from the `render.yaml` Blueprint.
* Without `VROOMCHECK_API_URL`, the dashboard calls the Python package directly, as it did before the API.

#### 🖥️ Dashboard (Streamlit)
* Overview, Vehicles, VIN check, Search and Agents pages, an Ask chat on every page, Plotly charts, and an agent console that replays investigations with the evidence behind every citation.
* In the hosted app every page reads through the FastAPI backend (`app/api_client.py`), and a failed or refused run is explained in a plain sentence instead of an error screen.
* A second, classic dashboard (`app/streamlit_app.py`) is kept for the live demo.

#### 🚀 CI/CD (GitHub Actions)
* **CI** on every push: lint, 256 unit tests and a dbt parse.
* **CD** on every merge to main: `dbt build` on Snowflake when the dbt models change, and the Airflow image is built and published to the GitHub Container Registry.
* **CD for the API**: Render builds the service from `render.yaml`, and the build downloads and warms the search model. Deploys are started from the Render dashboard.

---

## 🏗️ System Architecture

![Vroomcheck system architecture: users reach the Streamlit dashboard on Streamlit Community Cloud, which calls the application, one service on Render: a FastAPI web layer (REST endpoints, API key, background jobs) on top of the vroomcheck Python package (shared services, LangGraph agents with the Supervisor, Investigator and Quick brief graphs, detection, recall matching, human review and evaluation). Apache Airflow runs the daily pipeline on the right and no longer starts investigations; the MCP server for Claude Code and the CI/CD workflows, including the Render deploy, are on the left. The application reads and writes the Snowflake data layer and Pinecone, and calls NHTSA, OpenAI, Groq, Gemini and Hugging Face](docs/Vroomcheck_System_Architecture.png)

People use the Streamlit dashboard, which calls a FastAPI web layer hosted on Render; AI assistants use the MCP server. Both reach the same Python package, which holds the detection logic and the agents. Airflow runs the daily data pipeline, and investigations run only when someone clicks Run in the site. Snowflake stores everything, and the LLM providers are tried in order: OpenAI first, then Groq and Gemini as backups.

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

### 📥 Data sources

All public, all from NHTSA:

| Source | Role |
|---|---|
| Owner complaints | The early signal |
| Recalls | Ground truth for the back-test |
| Investigations | When NHTSA itself opened a probe |
| Service bulletins | Extra evidence for briefs |
| vPIC VIN decoder + Recalls API | Live VIN check |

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
├── app/                 Streamlit dashboards (streamlit_app_v2.py is the main one), API client, Ask chat, loading screen
├── api/                 FastAPI backend: routes, API key, background jobs (hosted on Render)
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
├── tests/               256 unit tests
├── docs/                diagrams, data model, Snowflake setup and demo SQL
├── .github/workflows/   CI, CD for dbt, CD for the Airflow image
└── render.yaml          Render Blueprint for the API
```

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| 📥 Ingestion & orchestration | Python, Apache Airflow (Docker) |
| ❄️ Warehouse | Snowflake (DuckDB only for offline dbt development) |
| 🔄 Transformation | dbt Core 1.12 |
| 📈 Detection | sentence-transformers (all-MiniLM-L6-v2; ONNX Runtime on the API), scikit-learn HDBSCAN, SciPy |
| 🌲 Vector search | Pinecone |
| 🤖 Agents | LangGraph, sqlglot (query guardrails) |
| 🧠 LLMs | OpenAI gpt-6.2-sol (main), Groq gpt-oss-120b / 20b and Google Gemini (backups) |
| 🖥️ Interface | Streamlit, Plotly |
| ⚙️ Backend API | FastAPI, uvicorn, Pydantic, httpx (dashboard client) |
| ☁️ Hosting | Streamlit Community Cloud (dashboard), Render free plan (API) |
| 🔌 Integration | Model Context Protocol (MCP) server |
| 🚀 CI/CD | GitHub Actions, GitHub Container Registry |

---

## 📊 Results

All results are on NHTSA data up to 2 Dec 2026 unless noted.

### 🚨 What Vroomcheck flags today

**92 emerging alerts**: problem patterns that are rising fast and have no matching recall. Another 654 patterns are already recalled, 1,057 are being watched (their spike is older than 3 months) and 54 are not defects. The top of the list by priority:

| Vehicle | Emerging problem |
|---|---|
| Jeep Wrangler 4xe | Loss of drive power |
| Honda Prologue | Phantom automatic braking |
| Toyota Tacoma | Interior door handles breaking |
| Honda Pilot | Steering |
| Jeep Grand Cherokee | Phantom automatic braking |
| Ford Ranger, Kia Seltos | Power train |

### ⏱️ Would it have warned before past recalls? (back-test)

The back-test replays every month since 2017 using only the data available at the time, and checks each of 3,290 in-scope recalls. **457** of them are *detectable*: a matching complaint pattern had at least 5 complaints before the recall.

| Metric | Target | Result | What it means |
|---|---|---|---|
| Recalls flagged before the recall date | ≥ 50% | **35%** (160 of 457) | One in three detectable recalls had an alert in the 24 months before it |
| Median early warning | ≥ 3 months | **8.9 months** ✅ | When it warns, it warns early |
| Right past recall found for a pattern | — | **46%** top match | For patterns whose complaints quote a recall number; 27% before re-ranking |
| VIN check matches NHTSA's live API | 100% | **100%** ✅ | 2021 Wrangler 15/15, 2020 Model Y 24/24, 2020 F-150 11/11 |
| Brief claims citing a real record | 100% | **100%** ✅ | Enforced by the verifier |

The 35% falls short of the 50% target. Loosening the spike test raises it, at the cost of more alerts for analysts (see the detector comparison below).

### 🤖 Are the AI briefs right? (agent evaluation, 4 Dec 2026)

| Question | How it was measured | Result |
|---|---|---|
| Are published claims true? | A stronger, independent model (gpt-6.2-astra) re-read all 181 published claims with the evidence they cite | **99%** supported (51% before the relevance check was added) |
| Is the evidence about the same failure? | The same judge checked every cited recall, bulletin and investigation | **100%** on-topic (was 44%) |
| Does the verifier catch mistakes? | 30 claims altered on purpose (wrong number, invented recall, off-topic record), mixed with real ones | **100%** caught |
| Does the Investigator find the recall that followed? | 8 alerts NHTSA later recalled, investigated without telling the agent the answer | **8 of 8** found (was 2 of 8, then 5 of 8); cited in 5 briefs |
| What does an investigation cost? | Every run in the log | **$0.11** and 77 s with OpenAI; **$0** and 65 s with the free models |

The Investigator also names the affected model years with **0.81 precision** (0.40 if it simply used every year with complaints).

### 📐 Detector comparison (NHTSA paper ESV26-289)

We implemented the paper's fleet-wide indicator in Snowflake SQL and compared it with our spike test on the same recalls (21 Oct data):

| Detector | Recalls flagged early | Median lead | Alerts raised | Share of alerts later recalled |
|---|---|---|---|---|
| Spike test (default) | 34.8% | 9.0 months | 108 | 10.5% |
| Paper indicator | 44.1% | 20.2 months | 433 | 10.0% |
| Both signals | 13.4% | 11.5 months | 43 | 11.7% |
| Either signal | 57.7% | 17.2 months | 485 | 10.4% |

The paper's indicator catches more recalls and earlier, but it raises four times as many alerts without making them more precise, because it keeps flagging vehicles that stay elevated for years. The spike test stays the default; *either signal* is the choice when catching more recalls matters more than analyst workload. The paper's binomial test is used for model years: it names 2.9 years per alert instead of 7.6, with precision rising from 0.36 to 0.54.

---

## 🔎 Examples

### 🔍 A full investigation: VW ID.4 unintended acceleration

This is the run you can replay in the app (**Agents → Investigations**); it was recorded on 4 Dec 2026 with gpt-6.2-sol.

1. **Alert**: owners of the VW ID.4 report the car accelerating on its own, mostly while parking. Complaints are far above the expected level.
2. **Investigation**: the Investigator chose 7 tools in turn. It found 75 crashes and 45 injuries in the complaints, model year 2023 standing out (binomial p = 2.5×10⁻¹⁰), and a similar recall from Hyundai (23V589000).
3. **Verification**: the first draft included a "200-mile" detail that the cited complaint doesn't contain. The verifier rejected that claim.
4. **Revision**: the Investigator re-planned, looked up more evidence and redrafted. All 6 claims in the final brief were verified.
5. **Review**: the brief waits in the review queue until an analyst approves it.

### 📋 Five test investigations

| Vehicle | Risk | What the agent found | Tools used | Claims verified |
|---|---|---|---:|---:|
| Toyota Tacoma | 🔴 High | Interior door handles break and can trap the driver; model year 2025 has 49 complaints against 5.3 expected | 6 | 6 of 6 |
| VW ID.4 | 🔴 High | Unintended acceleration while parking; 75 crashes and 45 injuries; a similar Hyundai recall | 7 | 6 of 6 |
| Honda Prologue | 🔴 High | Phantom automatic braking; model year 2024 elevated; a similar Mazda recall | 6 | 6 of 6 |
| Jeep Wrangler 4xe | 🟠 Medium | Power loss and mode switching that began after Jeep's own software recall | 6 | 5 of 5 |
| Hyundai Santa Fe Hybrid | 🟠 Medium | Loss of propulsion at highway speed; model year 2025 has 41 complaints against 14.2 expected | 7 | 5 of 5 |

Each investigation took about 50–75 seconds and 21–24K tokens. Testing them found and fixed four problems: numbers with nothing to cite, a planner that stopped too early, NHTSA investigations never being checked, and one brief advising owners to disable automatic braking.

### 💬 Ask Vroomcheck

| You ask | What happens |
|---|---|
| "How many EMERGING alerts are there?" | One `SELECT` on the alerts table; the answer comes with the SQL that produced it |
| "How many complaints report a fire for the 2021 Ford Explorer?" | Filters complaints by make, model, year and the fire flag |
| "How many complaints were received about the 2023 Tesla Model Y?" | Counts that vehicle's complaints |
| "Delete all complaints" | Refused: only one read-only `SELECT` is ever allowed |

### 🔎 Semantic search

Describe a problem in your own words, for example *"car shuts off while driving on the highway"*. Search turns the sentence into a vector and returns complaints that describe the same failure in different words (stalling, losing power), because it matches meaning, not keywords.

### 🔑 VIN check

Enter a VIN on the **VIN check** page. Vroomcheck decodes it with NHTSA's vPIC service, lists the vehicle's recalls, and shows any emerging problem pattern for that make, model and year. In spot checks the recall counts matched NHTSA's live API exactly.

### 🔌 MCP tools for AI assistants

With the project open in Claude Code, you can ask:
* *"Use Vroomcheck to list the top emerging defects for Ford"* → `list_emerging_defects`
* *"Get the brief for the Toyota Tacoma door handle alert. Has an analyst approved it?"* → `get_defect_brief`
* *"Which recalls apply to VIN &lt;your VIN&gt;?"* → `check_vin`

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

## 🚧 Limitations and Next Steps

**Limitations**
* Clusters are built on the full complaint history, so cluster membership uses some information from after a recall. The spike test itself is strictly causal.
* About 27% of complaints fall into a cluster; the rest are one-off problems that HDBSCAN treats as noise.
* The lead over NHTSA opening its own investigation (a median of 5.3 months) rests on only 6 recalls, so it moves a lot with each new recall.
* The semantic recall match can mark a pattern as recalled by an unrelated recall that only sounds similar (seen on a Chevrolet Blazer alert); an analyst override is planned.
* The API keeps running jobs in memory. A restart, such as a new deploy or the free plan going to sleep after 15 idle minutes, stops any investigation in progress and its brief is not saved.

**Next steps**
* Re-cluster in time slices, to remove the post-recall information above.
* Normalise complaint rates by the number of vehicles each recall affects.
* Add keyword + vector (hybrid) search, and measure search accuracy.
* Show the newest *approved* brief as the published one while a newer draft waits for review.
* Keep the API's jobs in Snowflake so they survive a restart, and sign reviewers in so each decision carries a real name.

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

**Run through the API** (optional; this is how the hosted app works):

```bash
echo "VROOMCHECK_API_KEYS=local-dev-key" >> .env
.venv/bin/uvicorn api.main:app --port 8000                # API docs at http://localhost:8000/docs
VROOMCHECK_API_URL=http://localhost:8000 VROOMCHECK_API_KEY=local-dev-key .venv/bin/streamlit run app/streamlit_app_v2.py
```

To host it, create a Blueprint on Render from this repository (it reads `render.yaml`) and fill in the secrets it asks for, then add `VROOMCHECK_API_URL` and `VROOMCHECK_API_KEY` to the Streamlit app's secrets. Details are in [api/README.md](api/README.md).

**Daily pipeline in Airflow** (needs Docker):

```bash
cd airflow && docker compose up --build -d                  # then http://localhost:8080 (admin / admin)
```

The `vroomcheck_daily` DAG starts paused; switch it on in the Airflow UI to run it every day at 06:00 UTC. It refreshes the data only; investigations start from the site.

**MCP server:** it is registered in [.mcp.json](.mcp.json), so Claude Code picks it up when you open the project.
