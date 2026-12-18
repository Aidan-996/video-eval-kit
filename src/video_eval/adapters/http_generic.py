"""Configurable REST adapter supporting sync/async and JSON/form/binary shapes."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import httpx

from ..config import ModelConfig
from ..http_retry import request_with_retry
from .base import GenerationResult, ModelAdapter
from .templates import MISSING, decode_base64_video, dig, render_template

_MISSING = MISSING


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
        qparams = render_template(cfg.params, ctx) if cfg.params else None
        endpoint = cfg.endpoint
        if not endpoint:
            raise RuntimeError(f"model '{cfg.name}' has no endpoint configured")

        resp = await self._create_request(cfg, endpoint, headers, qparams, body)

        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{stem}.mp4"
        if cfg.response_mode == "binary":
            return _write_binary(resp, out_path)

        data = resp.json()
        if cfg.result_path:
            value = dig(data, cfg.result_path)
            if value is _MISSING or not isinstance(value, str):
                raise RuntimeError(f"result_path '{cfg.result_path}' not found in response: {data}")
            job_id: str | None = None
            encoding: str = cfg.result_encoding
        else:
            raw_id = dig(data, cfg.id_path)
            if raw_id is _MISSING:
                raise RuntimeError(f"id_path '{cfg.id_path}' not found in response: {data}")
            job_id = str(raw_id)
            value, encoding = await self._poll(job_id)

        if encoding == "base64":
            out_path.write_bytes(decode_base64_video(value))
            meta = {"job_id": job_id, "encoding": "base64", "raw": data}
        else:
            await self._download(value, out_path)
            meta = {"job_id": job_id, "video_url": value, "raw": data}
        return GenerationResult(video_path=out_path, meta=meta, raw=data)

    async def _create_request(
        self,
        cfg: ModelConfig,
        endpoint: str,
        headers: dict[str, str],
        qparams: Any,
        body: Any,
    ) -> httpx.Response:
        common = {"headers": headers, "params": qparams, "timeout": self._timeout}
        if cfg.body_format == "multipart":
            handles = {k: Path(v).open("rb") for k, v in cfg.files.items()}
            try:
                return await request_with_retry(
                    self._client, cfg.method, endpoint, data=body, files=handles, **common
                )
            finally:
                for h in handles.values():
                    h.close()
        if cfg.body_format == "form":
            return await request_with_retry(self._client, cfg.method, endpoint, data=body, **common)
        return await request_with_retry(self._client, cfg.method, endpoint, json=body, **common)

    async def _poll(self, job_id: str) -> tuple[str, str]:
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
                video_value = dig(data, poll.video_url_path)
                if video_value is _MISSING or not isinstance(video_value, str):
                    raise RuntimeError(
                        f"video_url_path '{poll.video_url_path}' not found in poll response: {data}"
                    )
                return video_value, poll.video_encoding
            if status_s in {s.lower() for s in poll.failed_values}:
                raise RuntimeError(f"generation job {job_id} failed: {data}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"polling job {job_id} timed out after {poll.timeout}s")
            await asyncio.sleep(poll.interval)

    async def _download(self, url: str, out_path: Path) -> None:
        headers = self.cfg.download_headers or None
        async with self._client.stream("GET", url, headers=headers, timeout=self._timeout) as resp:
            resp.raise_for_status()
            with out_path.open("wb") as f:
                async for chunk in resp.aiter_bytes():
                    f.write(chunk)
        if out_path.stat().st_size == 0:
            raise RuntimeError(f"downloaded empty video from {url}")


def _write_binary(resp: httpx.Response, out_path: Path) -> GenerationResult:
    out_path.write_bytes(resp.content)
    if out_path.stat().st_size == 0:
        raise RuntimeError("endpoint returned empty binary video response")
    meta = {"response_mode": "binary", "content_type": resp.headers.get("content-type")}
    return GenerationResult(video_path=out_path, meta=meta)


def cfg_poll_timeout(cfg: ModelConfig) -> float:
    if cfg.poll is not None:
        return max(float(cfg.poll.timeout), 30.0)
    return 60.0
