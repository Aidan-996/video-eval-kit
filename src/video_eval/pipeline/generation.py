"""Batch video generation pipeline with cache, retries and per-provider limits."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from ..adapters import build_adapter
from ..cache import Cache, make_key
from ..config import Config
from ..probes import probe as media_probe
from .state import Prompt, artifact_paths, gen_params, load_prompts


async def run_generation(
    cfg: Config,
    limit: int | None = None,
    dry_run: bool = False,
    only_models: list[str] | None = None,
) -> dict[str, Any]:
    prompts = load_prompts(cfg.prompts_path)
    if limit is not None:
        prompts = prompts[:limit]
    models = [m for m in cfg.models if not only_models or m.name in only_models]
    paths = artifact_paths(cfg)
    summary: dict[str, Any] = {
        "planned": 0,
        "generated": 0,
        "skipped": 0,
        "failed": 0,
        "errors": [],
        "cost_estimate": 0.0,
    }

    with Cache(paths["cache"]) as cache:
        pending = _pending_jobs(cache, cfg, models, prompts, summary)
        summary["planned"] = len(pending)
        for m, _p, _k in pending:
            if m.price_per_minute:
                summary["cost_estimate"] += float(m.price_per_minute) * cfg.run.duration / 60.0
        summary["cost_estimate"] = round(summary["cost_estimate"], 4)
        if dry_run or not pending:
            return summary

        sem = asyncio.Semaphore(max(1, cfg.run.concurrency))
        provider_sems = _provider_semaphores(cfg, models)
        clients: dict[str, Any] = {}

        async def _one(m: Any, p: Prompt, key: str) -> None:
            async with provider_sems[m.provider or m.name]:
                async with sem:
                    await _generate_one(cfg, cache, paths, clients, m, p, key, summary)

        await asyncio.gather(*[_one(m, p, k) for m, p, k in pending])
        for a in clients.values():
            await a.aclose()
    return summary


def _pending_jobs(cache: Cache, cfg: Config, models, prompts, summary) -> list[tuple[Any, Prompt, str]]:
    pending: list[tuple[Any, Prompt, str]] = []
    for m in models:
        m_params = gen_params(cfg, m)
        for p in prompts:
            key = make_key(m.name, p.id, p.prompt, m_params)
            existing = cache.get(key)
            if existing and existing.status == "ok" and existing.video_path and Path(existing.video_path).exists():
                summary["skipped"] += 1
                continue
            pending.append((m, p, key))
    return pending


def _provider_semaphores(cfg: Config, models) -> dict[str, asyncio.Semaphore]:
    sems: dict[str, asyncio.Semaphore] = {}
    for m in models:
        prov = m.provider or m.name
        if prov not in sems:
            limit = int(cfg.run.provider_concurrency.get(prov, cfg.run.concurrency))
            sems[prov] = asyncio.Semaphore(max(1, limit))
    return sems


async def _generate_one(cfg, cache, paths, clients, m, p: Prompt, key: str, summary) -> None:
    adapter = clients.get(m.name)
    if adapter is None:
        adapter = build_adapter(m, timeout=cfg.run.request_timeout)
        clients[m.name] = adapter
    out_dir = paths["videos"] / m.name
    last_err: Exception | None = None
    for attempt in range(cfg.run.retries + 1):
        try:
            started = time.monotonic()
            result = await adapter.generate(p.prompt, out_dir, p.id, gen_params(cfg, m))
            elapsed = round(time.monotonic() - started, 2)
            probe_data = await asyncio.to_thread(media_probe, result.video_path)
            meta = {
                "adapter_meta": result.meta,
                "probe": probe_data,
                "elapsed_s": elapsed,
                "use_case": p.use_case,
                "capability": p.capability,
            }
            cache.put(key, m.name, p.id, p.prompt, "ok", str(result.video_path), None, meta)
            summary["generated"] += 1
            return
        except Exception as e:  # noqa: BLE001 - record and retry
            last_err = e
            if attempt < cfg.run.retries:
                await asyncio.sleep(cfg.run.retry_backoff * (attempt + 1))
    cache.put(key, m.name, p.id, p.prompt, "error", None, str(last_err), {})
    summary["failed"] += 1
    summary["errors"].append({"model": m.name, "prompt_id": p.id, "error": str(last_err)})
