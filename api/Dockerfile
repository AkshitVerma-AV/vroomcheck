# The Vroomcheck API server.
#
#   docker build -f api/Dockerfile -t vroomcheck-api .          (run from the repository root)
#   docker run -p 8080:8080 --env-file .env vroomcheck-api      then open http://localhost:8080/docs
#
# Keys are never baked in: pass them at run time (--env-file locally, Secret Manager on Cloud Run).
# On a host with no key file, put the Snowflake key text itself in SNOWFLAKE_PRIVATE_KEY.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VC_EMBED_ENGINE=onnx \
    VC_EMBED_CACHE=/opt/embed \
    PORT=8080

WORKDIR /srv
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY vroomcheck vroomcheck
COPY api api
COPY app/eval_results.json app/demo_run.json app/

# Check the imports and download the MiniLM search model (ONNX, no torch), so the first search does not wait
RUN python -m api.warm

RUN useradd --create-home vroomcheck && chown -R vroomcheck /srv /opt/embed
USER vroomcheck

EXPOSE 8080
# One worker: background jobs and rate limits are kept in this process's memory (see api/jobs.py)
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
