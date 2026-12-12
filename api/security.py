"""Who may call the API, and how often the paid endpoints may be called.

Every endpoint except /health needs a key in the X-API-Key header. Endpoints that spend LLM credit also
count calls per key per hour (an in-memory window, so the count is per server instance and resets on a
restart; enough for one Cloud Run instance, swap for Redis when there are several).

Reviewer names still come from the request body, as on the dashboard. Once the API has real user logins,
the reviewer should come from the login instead (docs/open_issues.md 4.4).
"""
from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections import deque

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from api.settings import settings

_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="Your Vroomcheck API key")


def require_api_key(key: str | None = Depends(_header)) -> str:
    """The caller's key, checked in constant time. Returns a short fingerprint used for rate limits."""
    if not settings.api_keys:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "The API has no keys configured (set VROOMCHECK_API_KEYS), so it refuses all calls.")
    if not key or not any(secrets.compare_digest(key, k) for k in settings.api_keys):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or wrong API key (X-API-Key header).",
                            headers={"WWW-Authenticate": "APIKey"})
    return hashlib.sha256(key.encode()).hexdigest()[:12]


class RateLimiter:
    """At most `limit()` calls per key in any rolling hour."""

    def __init__(self, name: str, limit) -> None:
        self.name, self.limit = name, limit
        self._calls: dict[str, deque] = {}
        self._lock = threading.Lock()

    def __call__(self, request: Request, key_id: str = Depends(require_api_key)) -> str:
        return self.hit(key_id)

    def hit(self, key_id: str) -> str:
        """Count one call for this key, or raise 429 if the hour's limit is used up."""
        now, limit = time.time(), self.limit()
        if limit <= 0:                                   # 0: no limit (the default)
            return key_id
        with self._lock:
            calls = self._calls.setdefault(key_id, deque())
            while calls and now - calls[0] > 3600:
                calls.popleft()
            if len(calls) >= limit:
                wait = int(3600 - (now - calls[0])) + 1
                raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                                    f"Limit reached: {limit} {self.name} calls per hour. Try again in {-(-wait // 60)} min.",
                                    headers={"Retry-After": str(wait)})
            calls.append(now)
        return key_id

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()


ask_limit = RateLimiter("Ask Vroomcheck", lambda: settings.ask_per_hour)
runs_limit = RateLimiter("agent run", lambda: settings.runs_per_hour)
