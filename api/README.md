# Vroomcheck API

A FastAPI backend that serves the warehouse, the agents and the review step over HTTP. The goal: the
Streamlit dashboard (and any future frontend) calls this API instead of importing the Python code, so the
Snowflake, Pinecone and LLM keys live only on the API server.

```
Streamlit (Community Cloud) ──HTTPS + X-API-Key──► Vroomcheck API (Cloud Run) ──► Snowflake · Pinecone · LLMs
```

The API wraps the existing functions in `vroomcheck/` unchanged; it adds no new business logic.

## Run it locally

```bash
pip install -r requirements.txt                       # fastapi and uvicorn are in it
echo "VROOMCHECK_API_KEYS=dev-key-change-me" >> .env  # any long random string
uvicorn api.main:app --reload --port 8000
```

Open http://localhost:8000/docs, click **Authorize**, enter the key, and try any endpoint.
It reads Snowflake, like the dashboard: page views wake the X-Small warehouse (cached for 10-30 minutes).
The local DuckDB file is only the dbt dev target; several queries use Snowflake SQL and fail on it.

## Endpoints

| Area | Endpoints |
|---|---|
| System | `GET /health` (no key) · `GET /meta` |
| Data (no LLM) | `GET /overview` · `/vehicles` · `/vehicles/{make}/{model}` · `/alerts` · `/clusters/{id}` · `/clusters/{id}/similar-recalls` · `/proof` · `/backtest/summary` · `/vin/{vin}` · `/search?q=` · `/evaluation` |
| Briefs and runs | `GET /briefs/{cluster_id}` · `/runs?cluster_id=` · `/runs/{run_id}/steps` · `/runs/{run_id}/brief` · `/demo-run` |
| Review | `GET /reviews/queue` · `/reviews/history` · `POST /reviews` |
| Agents (jobs) | `POST /investigations` · `GET /supervisor/plan` · `GET /supervisor/status` · `POST /supervisor/runs` · `GET /jobs` · `GET /jobs/{job_id}` |
| Ask Vroomcheck | `POST /ask` · `GET /ask/recent` · `POST /ask/rerun` |

**Slow work runs as a job.** `POST /investigations`, `POST /supervisor/runs` and a send-back
(`POST /reviews` with `"decision": "send_back"`) answer `202` with a `job_id` at once; poll
`GET /jobs/{job_id}` until `status` is `succeeded` (the result is in `result`) or `failed`.

## Use it from the dashboard

The v2 dashboard (and the Ask page) import their data and agent functions from `app/api_client.py`:

- `VROOMCHECK_API_URL` set: every call goes to this API with `VROOMCHECK_API_KEY`; investigations,
  Supervisor runs and send-backs run here as jobs and the dashboard polls them.
- `VROOMCHECK_API_URL` unset: the dashboard calls the backend code directly, as before.

Locally, in two terminals:

```bash
VROOMCHECK_API_KEYS=local-dev-key uvicorn api.main:app --port 8000
```

```bash
VROOMCHECK_API_URL=http://localhost:8000 VROOMCHECK_API_KEY=local-dev-key streamlit run app/streamlit_app_v2.py
```

On Streamlit Community Cloud, put both in the app's secrets. The dashboard then needs no Snowflake or LLM keys
for its pages, only the API's address and key.

## Safety

- **API key on every call** except `/health` (`X-API-Key` header). With no key configured the API refuses
  everything (503), so it can never run open by mistake.
- **No usage limits by default** (no outside users yet). Hourly limits per key can be switched on with
  `VC_API_ASK_PER_HOUR` and `VC_API_RUNS_PER_HOUR` (investigations, Supervisor runs and send-backs) before the
  site is opened to the public. When an AI provider's own limit is hit, the dashboard says so.
- **Investigations start only from the site** (Run, Supervisor, Send back): the daily pipeline and the MCP
  tools never start one.
- **One run per alert at a time.** A second Run on an alert that is already being investigated joins that run
  (`joined: true`, same job id) and gets its brief, without a second paid run. The same
  goes for a second Supervisor click. A send-back while the alert is being investigated is refused (409),
  since it carries the analyst's comment.
- **No error details leak:** an unexpected error returns only an id; the full trace is in the server log.
- **Still to do:** reviewer names come from the request body, as on the dashboard. With real user logins
  the reviewer should come from the login (open issue 4.4).

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `VROOMCHECK_API_KEYS` | (none) | Comma-separated keys clients may use. Required. |
| `VC_API_ASK_PER_HOUR` | 0 (no limit) | Ask Vroomcheck questions per key per hour |
| `VC_API_RUNS_PER_HOUR` | 0 (no limit) | Agent runs per key per hour |
| `VC_API_JOB_WORKERS` | 2 | Agent jobs running at once |
| `VC_API_CORS_ORIGINS` | (none) | Browser origins allowed to call the API. Not needed for Streamlit, which calls from its server. |

Everything else (Snowflake, Pinecone, LLM keys, `VC_BACKEND`) is the same `.env` the rest of the project uses.
On a host with no key file, put the Snowflake private key text in `SNOWFLAKE_PRIVATE_KEY`.

## Deploy: Render free tier (no credit card)

`render.yaml` is a Render Blueprint for a **free** web service (512 MB, 0.1 CPU, 750 hours a month):

1. Render dashboard → **New → Blueprint** → this repository, branch `ethan-fastapi-dev`.
2. Fill in the secrets it asks for (`VROOMCHECK_API_KEYS`, the Snowflake login of `VROOMCHECK_APP` with the key
   text in `SNOWFLAKE_PRIVATE_KEY`, the LLM keys, optionally Pinecone). They live in Render, never in the repository.
3. Deploy, then open `https://<service>.onrender.com/health`.

How it fits in 512 MB: search embeds the query with the same MiniLM model as the stored vectors, run with
**ONNX Runtime instead of torch** (`VC_EMBED_ENGINE=onnx`; identical vectors), with its memory pool off and
texts in batches of 8. Measured in a Docker container held to 512 MB: 123 MB at start, about 350 MB after
every page and a search, and 368 MB at the peak of a full investigation. (Batches of 256 ran it out of memory.)
Three investigations on different alerts at once peaked at 373 MB.

Free-tier limits: the service sleeps after 15 minutes without traffic and the next request waits about a
minute while it wakes. Two investigations run at once (`VC_API_JOB_WORKERS=2`); more wait in line. A job keeps
the service awake, because the dashboard polls it. Running several at once helps most on OpenAI: on Groq's free
tier, parallel runs share one per-minute token limit (three at once took 4-5 minutes each, mostly waiting on it).

## Deploy: Docker (Google Cloud Run or any container host)

```bash
docker build -f api/Dockerfile -t vroomcheck-api .
```

The image uses the same ONNX search model and runs in 512 MB. On Cloud Run: keys in Secret Manager,
**CPU always allocated** (background jobs keep running after the 202 answer), **one worker**,
`min-instances 0`. Cloud Run's free tier needs a billing account.

Jobs and rate-limit counts are kept in memory: fine for one instance. With several instances, move them to
Redis (or Cloud Tasks) first.

## Tests

`pytest tests/test_api.py` covers keys, JSON conversion, input checks, the review step, jobs and rate limits,
with fakes in place of Snowflake and the agents. `pytest tests/test_api_client.py` runs the dashboard's client
against the API and checks it returns what the pages expect (DataFrames with timestamps, the same errors).
`pytest tests/test_embed_engine.py` checks that the ONNX and torch engines give the same vectors.
