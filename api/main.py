"""The Vroomcheck API application.

    uvicorn api.main:app --reload --port 8000      local development; interactive docs at /docs
    docker build -f api/Dockerfile -t vroomcheck-api .   the image for Cloud Run (see api/README.md)
"""
from __future__ import annotations

import logging
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api import __version__
from api.routers import agents, data
from api.settings import settings
from vroomcheck import config

log = logging.getLogger("api")

app = FastAPI(
    title="Vroomcheck API",
    version=__version__,
    description=("Early warning for vehicle safety defects: NHTSA complaint patterns, verified AI briefs, "
                 "the analyst review step and Ask Vroomcheck. Send your key in the `X-API-Key` header. "
                 "Slow agent work returns a job id; poll `GET /jobs/{job_id}`."),
)

if settings.cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                       allow_headers=["X-API-Key", "Content-Type"])


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception) -> JSONResponse:
    """Log the full error on the server; tell the client only an id to look it up by."""
    error_id = uuid.uuid4().hex[:8]
    log.exception("error %s on %s %s", error_id, request.method, request.url.path)
    return JSONResponse({"detail": f"Internal error (id {error_id}); see the API server log."}, status_code=500)


@app.get("/health", tags=["system"], summary="Is the API up? (no key needed, no database call)")
def health():
    return {"status": "ok", "version": __version__, "backend": config.BACKEND,
            "keys_configured": bool(settings.api_keys)}


app.include_router(data.router)
app.include_router(agents.router)
