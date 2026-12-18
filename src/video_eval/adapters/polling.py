"""Async job waiting: polling, SSE streaming and best-effort cancellation."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

from ..config import ModelConfig, PollConfig
from ..http_retry import request_with_retry
from .templates import MISSING, dig, render_template


async def wait_for_result(
    client: httpx.AsyncClient,
    cfg: ModelConfig,
    job_id: str,
    max_timeout: float,
) -> tuple[str, str]:
    poll = cfg.poll
    assert poll is not None
    try:
        if poll.mode == "sse":
            return await _poll_sse(client, cfg, poll, job_id, max_timeout)
        return await _poll_http(client, cfg, poll, job_id, max_timeout)
    except Exception:
        await cancel_job(client, cfg, job_id, max_timeout)
        raise


def _parse_payload(data: dict[str, Any], poll: PollConfig, job_id: str) -> tuple[str, str] | None:
    status = dig(data, poll.status_path)
    status_s = str(status).lower() if status is not MISSING else ""
    if status_s in {s.lower() for s in poll.done_values}:
        value = dig(data, poll.video_url_path)
        if value is MISSING or not isinstance(value, str):
            raise RuntimeError(f"video_url_path '{poll.video_url_path}' not found in poll response: {data}")
        return value, poll.video_encoding
    if status_s in {s.lower() for s in poll.failed_values}:
        raise RuntimeError(f"generation job {job_id} failed: {data}")
    return None


async def _poll_http(
    client: httpx.AsyncClient,
    cfg: ModelConfig,
    poll: PollConfig,
    job_id: str,
    max_timeout: float,
) -> tuple[str, str]:
    ctx = {"id": job_id}
    url = render_template(poll.url, ctx)
    headers = render_template({**cfg.headers, **poll.headers}, ctx)
    body = render_template(poll.body, ctx) if poll.body is not None else None
    deadline = time.monotonic() + poll.timeout
    while True:
        remaining = max(1.0, deadline - time.monotonic())
        resp = await request_with_retry(
            client,
            poll.method,
            url,
            headers=headers,
            json=body,
            timeout=min(max_timeout, remaining + 5.0),
        )
        result = _parse_payload(resp.json(), poll, job_id)
        if result is not None:
            return result
        if time.monotonic() >= deadline:
            raise TimeoutError(f"polling job {job_id} timed out after {poll.timeout}s")
        await asyncio.sleep(poll.interval)


async def _poll_sse(
    client: httpx.AsyncClient,
    cfg: ModelConfig,
    poll: PollConfig,
    job_id: str,
    max_timeout: float,
) -> tuple[str, str]:
    ctx = {"id": job_id}
    url = render_template(poll.url, ctx)
    headers = render_template({**cfg.headers, **poll.headers}, ctx)
    headers["Accept"] = "text/event-stream"
    deadline = time.monotonic() + poll.timeout
    timeout = httpx.Timeout(max_timeout, connect=min(30.0, max_timeout))
    async with client.stream("GET", url, headers=headers, timeout=timeout) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"SSE job {job_id} timed out after {poll.timeout}s")
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload in ("", "[DONE]"):
                continue
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                result = _parse_payload(data, poll, job_id)
                if result is not None:
                    return result
    raise RuntimeError(f"SSE stream ended before job {job_id} completed")


async def cancel_job(
    client: httpx.AsyncClient,
    cfg: ModelConfig,
    job_id: str,
    max_timeout: float,
) -> None:
    poll = cfg.poll
    if not poll or not poll.cancel_url:
        return
    ctx = {"id": job_id}
    url = render_template(poll.cancel_url, ctx)
    headers = render_template({**cfg.headers, **poll.cancel_headers}, ctx)
    body = render_template(poll.cancel_body, ctx) if poll.cancel_body is not None else None
    try:
        await client.request(poll.cancel_method, url, headers=headers, json=body, timeout=min(max_timeout, 30.0))
    except Exception:  # noqa: BLE001 - best-effort cleanup
        return
