# The Vroomcheck API server.
#
#   docker build -f api/Dockerfile -t vroomcheck-api .          (run from the repository root)
#   docker run -p 8080:8080 --env-file .env vroomcheck-api      then open http://localhost:8080/docs
#
# Keys are never baked in: pass them at run time (--env-file locally, Secret Manager on Cloud Run).
# On a host with no key file, put the Snowflake key text itself in SNOWFLAKE_PRIVATE_KEY.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    PORT=8080

WORKDIR /srv
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Download the MiniLM embedding model at build time, so the first search does not wait for it
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY vroomcheck vroomcheck
COPY api api
COPY app/eval_results.json app/demo_run.json app/

RUN useradd --create-home vroomcheck && chown -R vroomcheck /srv /opt/hf
USER vroomcheck

EXPOSE 8080
# One worker: background jobs and rate limits are kept in this process's memory (see api/jobs.py)
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
