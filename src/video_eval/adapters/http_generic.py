"""Configurable REST adapter.

Supports two common API shapes:

1. Synchronous: create call returns a video URL directly (`result_path`).
2. Asynchronous: create call returns a job id (`id_path`), then poll `poll.url`
   until `poll.status_path` hits a done value, finally download `poll.video_url_path`.

Template placeholders like ``{{prompt}}`` and ``{{id}}`` are substituted in
headers, URLs and request bodies. ``{field}`` dotted paths are used to dig
into JSON responses.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import httpx

from ..config import ModelConfig
from ..http_retry import request_with_retry
from .base import GenerationResult, ModelAdapter


_MISSING = object()


def dig(obj: Any, path: str | None) -> Any:
    """Resolve a dotted path like ``data.0.video_url`` inside nested JSON."""
    if path is None:
        return obj
    cur = obj
    for part in path.split("."):
        if part == "":
            continue
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return _MISSING
        elif isinstance(cur, dict):
            if part not in cur:
                return _MISSING
            cur = cur[part]
        else:
            return _MISSING
    return cur


def render_template(value: Any, ctx: dict[str, str]) -> Any:
    """Recursively replace ``{{key}}`` placeholders in strings."""

    def sub(s: str) -> str:
        out = s
        for k, v in ctx.items():
            out = out.replace("{{" + k + "}}", v)
        return out

    if isinstance(value, str):
        return sub(value)
    if isinstance(value, list):
        return [render_template(v, ctx) for v in value]
    if isinstance(value, dict):
        return {sub(str(k)): render_template(v, ctx) for k, v in value.items()}
    return value


class HttpGenericAdapter(ModelAdapter):
    def __init__(
        self,
        cfg: ModelConfig,
        client: httpx.AsyncClient | None = None,
        timeout: float = 60.0,
    ) -> None:
        super().__init__(cfg)
        self._owns_client = client is None
        self._timeout = max(float(timeout), float(cfg_poll_timeout(cfg)) if cfg.poll else 30.0)
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout, connect=min(30.0, self._timeout))
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def generate(self, prompt: str, out_dir: Path, stem: str, params: dict[str, Any]) -> GenerationResult:
        cfg: ModelConfig = self.cfg
        ctx = {"prompt": prompt}
        headers = render_template(cfg.headers, ctx)
        body = render_template(cfg.body, ctx)

        resp = await request_with_retry(
            self._client,
            cfg.method,
            cfg.endpoint,
            headers=headers,
            json=body,
            timeout=self._timeout,
        )
        data = resp.json()

        if cfg.result_path:
            video_url = dig(data, cfg.result_path)
            if video_url is _MISSING or not isinstance(video_url, str):
                raise RuntimeError(f"result_path '{cfg.result_path}' not found in response: {data}")
            job_id = None
        else:
            job_id = dig(data, cfg.id_path)
            if job_id is _MISSING:
                raise RuntimeError(f"id_path '{cfg.id_path}' not found in response: {data}")
            job_id = str(job_id)
            video_url = await self._poll(str(job_id))

        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{stem}.mp4"
        await self._download(video_url, out_path)
        meta = {"job_id": job_id, "video_url": video_url, "raw": data}
        return GenerationResult(video_path=out_path, meta=meta, raw=data)

    async def _poll(self, job_id: str) -> str:
        cfg: ModelConfig = self.cfg
        poll = cfg.poll
        assert poll is not None
        ctx = {"id": job_id}
        url = render_template(poll.url, ctx)
        headers = render_template({**cfg.headers, **poll.headers}, ctx)
        body = render_template(poll.body, ctx) if poll.body is not None else None
        deadline = time.monotonic() + poll.timeout

        while True:
            remaining = max(1.0, deadline - time.monotonic())
            resp = await request_with_retry(
                self._client,
                poll.method,
                url,
                headers=headers,
                json=body,
                timeout=min(self._timeout, remaining + 5.0),
            )
            data = resp.json()
            status = dig(data, poll.status_path)
            status_s = str(status).lower() if status is not _MISSING else ""
            if status_s in {s.lower() for s in poll.done_values}:
                video_url = dig(data, poll.video_url_path)
                if video_url is _MISSING or not isinstance(video_url, str):
                    raise RuntimeError(
                        f"video_url_path '{poll.video_url_path}' not found in poll response: {data}"
                    )
                return video_url
            if status_s in {s.lower() for s in poll.failed_values}:
                raise RuntimeError(f"generation job {job_id} failed: {data}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"polling job {job_id} timed out after {poll.timeout}s")
            await asyncio.sleep(poll.interval)

    async def _download(self, url: str, out_path: Path) -> None:
        async with self._client.stream("GET", url, timeout=self._timeout) as resp:
            resp.raise_for_status()
            with out_path.open("wb") as f:
                async for chunk in resp.aiter_bytes():
                    f.write(chunk)
        if out_path.stat().st_size == 0:
            raise RuntimeError(f"downloaded empty video from {url}")


def cfg_poll_timeout(cfg: ModelConfig) -> float:
    if cfg.poll is not None:
        return max(float(cfg.poll.timeout), 30.0)
    return 60.0
