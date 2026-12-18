"""HTTP retry helper that honours 429/503 and the Retry-After header."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

RETRYABLE_STATUS = {429, 503}


def parse_retry_after(value: str | None) -> float | None:
    """Parse Retry-After as delta-seconds or HTTP-date. Returns seconds or None."""
    if not value:
        return None
    v = value.strip()
    try:
        return max(0.0, float(v))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(v)
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return None


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    max_retries: int = 3,
    max_wait: float = 120.0,
    sleep: Callable[[float], Awaitable[Any]] | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """Send a request, retrying 429/503 and sleeping per Retry-After.

    Falls back to exponential backoff when Retry-After is absent. Non-retryable
    statuses raise immediately via ``raise_for_status``.
    """
    sleeper = sleep or asyncio.sleep
    for attempt in range(max_retries + 1):
        resp = await client.request(method, url, **kwargs)
        if resp.status_code in RETRYABLE_STATUS and attempt < max_retries:
            wait = parse_retry_after(resp.headers.get("Retry-After"))
            if wait is None:
                wait = 2.0**attempt
            await sleeper(min(max_wait, max(0.0, wait)))
            continue
        resp.raise_for_status()
        return resp
    raise RuntimeError("unreachable")  # pragma: no cover
