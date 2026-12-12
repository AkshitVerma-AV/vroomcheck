"""Background jobs for the slow agent work (an investigation takes 1-3 minutes).

The API answers a POST at once with a job id (202 Accepted); the client asks GET /jobs/{id} until the
status is "succeeded" or "failed". Jobs run in a small thread pool on this server.

Kept in memory: a restart forgets the job list, but every agent step is still logged to ML.AGENT_RUNS,
so nothing about the run itself is lost. On Cloud Run, give the service "CPU always allocated"
(instance-based billing), otherwise the CPU is throttled after the 202 answer and the job stalls.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from api.serialize import jsonable
from api.settings import settings

log = logging.getLogger(__name__)
KEEP = 200            # finished jobs remembered per server


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Busy(RuntimeError):
    """The same alert already has a job queued or running (raised only where joining it makes no sense)."""


class JobStore:
    def __init__(self, workers: int) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="vc-job")
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        self._done: dict[str, threading.Event] = {}

    def submit(self, kind: str, params: dict, fn: Callable[[], Any], summarise: Callable[[Any], Any] = jsonable,
               lock_key: str | None = None) -> dict:
        """Queue fn(). lock_key (e.g. an alert id) stops two jobs on the same alert at once."""
        with self._lock:
            if lock_key and self._active(lock_key):
                raise Busy(f"{lock_key} is already being investigated; try again when that run finishes")
            job_id = f"job-{uuid.uuid4().hex[:12]}"
            job = {"job_id": job_id, "kind": kind, "params": jsonable(params), "status": "queued",
                   "created_at": _now(), "started_at": None, "finished_at": None, "seconds": None,
                   "result": None, "error": None, "lock_key": lock_key}
            self._jobs[job_id] = job
            self._done[job_id] = threading.Event()
            while len(self._jobs) > KEEP:
                old, _ = self._jobs.popitem(last=False)
                self._done.pop(old, None)
        self._pool.submit(self._run, job_id, fn, summarise)
        return self.get(job_id)

    def _run(self, job_id: str, fn: Callable[[], Any], summarise: Callable[[Any], Any]) -> None:
        self._update(job_id, status="running", started_at=_now())
        t0 = time.perf_counter()
        try:
            result = summarise(fn())
            self._update(job_id, status="succeeded", result=result)
        except Exception as e:                       # the job reports the failure; the server keeps running
            log.exception("job %s failed", job_id)
            self._update(job_id, status="failed", error=f"{type(e).__name__}: {e}"[:500])
        finally:
            self._update(job_id, finished_at=_now(), seconds=round(time.perf_counter() - t0, 1))
            ev = self._done.get(job_id)
            if ev:
                ev.set()

    def _active(self, lock_key: str) -> dict | None:
        return next((j for j in reversed(self._jobs.values())
                     if j["lock_key"] == lock_key and j["status"] in ("queued", "running")), None)

    def active(self, lock_key: str) -> dict | None:
        """The job queued or running for this alert (or "supervisor"), if any: a second request joins it."""
        with self._lock:
            job = self._active(lock_key)
        return self.get(job["job_id"]) if job else None

    def submit_or_join(self, kind: str, params: dict, fn: Callable[[], Any], summarise: Callable[[Any], Any],
                       lock_key: str, before_new: Callable[[], None] | None = None) -> tuple[dict, bool]:
        """Join the job already running for lock_key, or start one. Returns (job, joined).
        before_new runs only when a new job starts (the rate limit: joining a run costs nothing)."""
        while True:
            running = self.active(lock_key)
            if running:
                return running, True
            if before_new:
                before_new()
                before_new = None                    # counted once, even if another request wins the race
            try:
                return self.submit(kind, params, fn, summarise, lock_key=lock_key), False
            except Busy:                             # someone started it between the check and the submit
                continue

    def _update(self, job_id: str, **fields) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return {k: v for k, v in job.items() if k != "lock_key"} if job else None

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            ids = list(self._jobs)[-limit:][::-1]
        return [self.get(i) for i in ids]

    def wait(self, job_id: str, timeout: float = 10) -> dict | None:
        """Block until the job finishes (for tests and scripts)."""
        ev = self._done.get(job_id)
        if ev:
            ev.wait(timeout)
        return self.get(job_id)


store = JobStore(settings.job_workers)
