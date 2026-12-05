# Hosting the v2 dashboard on Streamlit Community Cloud

The hosted dashboard runs `app/streamlit_app_v2.py` against the shared Snowflake database with its own
read-only user, `VROOMCHECK_APP`. Nothing here changes how the dashboard runs on a laptop.

## What the code does for the hosted copy

| Need | How |
|---|---|
| Packages | `app/requirements.txt`. Community Cloud reads the file next to the entry file before the one at the root. It has CPU-only torch and leaves out dbt, the MCP server and pytest. |
| Snowflake login without a key file | `SNOWFLAKE_PRIVATE_KEY` holds the key text. It is used only when `SNOWFLAKE_PRIVATE_KEY_PATH` is empty (`vroomcheck/db.py`). |
| Read-only role as the main role | With `SNOWFLAKE_ROLE=VROOMCHECK_READER` the connection skips `create schema` and is held to that one role. The brief tables are created only when missing, because `create table if not exists` needs CREATE TABLE even when the table exists. |

## 1. Snowflake user (done 4 Dec 2026)

A Snowflake admin created `VROOMCHECK_APP` (TYPE = SERVICE, default role `VROOMCHECK_READER`, warehouse
`VROOMCHECK_WH`) with a key made only for this app. The private key stays with the person deploying, and
goes into the Community Cloud secrets box and nowhere else.

`VROOMCHECK_READER` reads MARTS and ML. It can also add rows to `ML.AGENT_RUNS` and `ML.BRIEFS` and update
`ML.BRIEFS`. So Ask's run log is saved, and ▶ Run and the Supervisor could save briefs. It cannot write
`ML.BRIEF_REVIEWS`, so a Review decision fails instead of being saved.

## 2. Create the app

1. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and choose **Create app**.
2. Repository `AkshitVerma-AV/vroomcheck`, branch `main`, main file path `app/streamlit_app_v2.py`.
3. **Advanced settings**:
   - Python version **3.12**, or 3.13. `app/requirements.txt` has a CPU torch link for each.
   - **Secrets**: paste the block below with the real values filled in.

```toml
SNOWFLAKE_ACCOUNT = "<orgname>-<accountname>"
SNOWFLAKE_USER = "VROOMCHECK_APP"
SNOWFLAKE_ROLE = "VROOMCHECK_READER"
SNOWFLAKE_WAREHOUSE = "VROOMCHECK_WH"
SNOWFLAKE_DATABASE = "VROOMCHECK"
SNOWFLAKE_PRIVATE_KEY = """
-----BEGIN PRIVATE KEY-----
<the lines of app_key.p8>
-----END PRIVATE KEY-----
"""

# LLM for Ask and the agents: one of these
OPENAI_API_KEY = "<key>"
VC_OPENAI_ROLES = "plan,draft"
# GROQ_API_KEY = "<key>"

# Optional: without it, search uses Snowflake's vectors
# PINECONE_API_KEY = "<key>"
```

Keep every value at the top level of the TOML, not inside a `[section]`. Community Cloud turns
top-level secrets into environment variables, which is where `vroomcheck/config.py` reads them. Do not
set `HF_HUB_OFFLINE`: the first search downloads the MiniLM model (about 90 MB).

## 3. Who can see it

The repository is public, so the app is public by default. Under **App settings → Sharing**, choose "Only
specific people can view this app" and add the team's and the instructor's email addresses.

## 4. Check it

Open each section, run one search and ask one question. The first search loads the language model and
takes noticeably longer than later ones. Watch the logs under **Manage app** for memory errors. Apps go to
sleep after a period without visitors, so open the app shortly before a demo.
