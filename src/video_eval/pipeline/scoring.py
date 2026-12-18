"""Pointwise VLM scoring pipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from ..cache import Cache, Generation
from ..config import Config
from ..judges import build_judge
from ..judges.frames import require_ffmpeg_for
from .fingerprints import score_fingerprint
from .state import Prompt, artifact_paths, load_prompts, probe_of, require_video_path


async def run_scoring(
    cfg: Config,
    limit: int | None = None,
    only_models: list[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
    max_calls: int | None = None,
) -> dict[str, Any]:
    prompts = {p.id: p for p in load_prompts(cfg.prompts_path)}
    if limit is not None:
        keep = {p.id for p in list(prompts.values())[:limit]}
        prompts = {k: v for k, v in prompts.items() if k in keep}
    models = [m for m in cfg.models if not only_models or m.name in only_models]
    paths = artifact_paths(cfg)
    summary: dict[str, Any] = {
        "planned": 0,
        "scored": 0,
        "skipped": 0,
        "failed": 0,
        "remaining": 0,
        "judge_calls": 0,
        "cost_estimate": 0.0,
        "errors": [],
    }

    with Cache(paths["cache"]) as cache:
        jobs = _collect_jobs(cache, cfg, models, prompts, paths, force, summary)
        summary["planned"] = len(jobs)
        summary["judge_calls"] = len(jobs) * cfg.judge.repeats
        if cfg.judge.price_per_call:
            summary["cost_estimate"] = round(float(cfg.judge.price_per_call) * summary["judge_calls"], 4)
        if dry_run or not jobs:
            return summary

        jobs = _apply_cap(jobs, cfg, max_calls, summary)
        if not jobs:
            return summary
        for gen in jobs:
            require_ffmpeg_for(require_video_path(gen))

        judge = build_judge(cfg.judge)
        sem = asyncio.Semaphore(max(1, min(cfg.run.concurrency, cfg.judge.max_concurrency or cfg.run.concurrency)))

        async def _one(gen: Generation) -> None:
            async with sem:
                await _score_one(cfg, judge, gen, prompts[gen.prompt_id], paths, summary)

        try:
            await asyncio.gather(*[_one(g) for g in jobs])
        finally:
            await judge.aclose()
    return summary


def _collect_jobs(cache, cfg, models, prompts, paths, force, summary) -> list[Generation]:
    jobs: list[Generation] = []
    for m in models:
        for gen in cache.list(model=m.name, status="ok"):
            if gen.prompt_id not in prompts or not gen.video_path or not Path(gen.video_path).exists():
                continue
            out_file = paths["scores"] / m.name / f"{gen.prompt_id}.json"
            if out_file.exists() and not force:
                if _cached_fingerprint(out_file) == score_fingerprint(gen.prompt, cfg):
                    summary["skipped"] += 1
                    continue
            jobs.append(gen)
    return jobs


def _cached_fingerprint(out_file: Path) -> str | None:
    try:
        cached = json.loads(out_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    fp = cached.get("fingerprint")
    return str(fp) if fp is not None else None


def _apply_cap(jobs: list[Generation], cfg: Config, max_calls: int | None, summary) -> list[Generation]:
    effective_cap = max_calls if max_calls is not None else cfg.run.max_score_calls
    if effective_cap is None:
        return jobs
    cap = max(0, int(effective_cap))
    summary["remaining"] = max(0, len(jobs) - cap)
    return jobs[:cap]


async def _score_one(cfg, judge, gen: Generation, pr: Prompt, paths, summary) -> None:
    try:
        res = await judge.score(require_video_path(gen), gen.prompt, probe_of(gen))
        out_file = paths["scores"] / gen.model / f"{gen.prompt_id}.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": gen.model,
            "prompt_id": gen.prompt_id,
            "prompt": gen.prompt,
            "use_case": pr.use_case,
            "capability": pr.capability,
            "fingerprint": score_fingerprint(gen.prompt, cfg),
            "scores": res.scores,
            "overall": res.overall,
            "repeat_scores": res.repeat_scores,
            "rationale": res.rationale,
            "raw": res.raw,
        }
        out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["scored"] += 1
    except Exception as e:  # noqa: BLE001
        summary["failed"] += 1
        summary["errors"].append({"model": gen.model, "prompt_id": gen.prompt_id, "error": str(e)})
