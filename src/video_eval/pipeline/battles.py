"""Blind pairwise battle pipeline producing auditable vote records."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from ..cache import Cache, Generation
from ..config import Config
from ..judges import build_judge
from ..judges.frames import require_ffmpeg_for
from ..stats.bradley_terry import is_connected
from .fingerprints import score_fingerprint
from .planning import plan_pairs
from .state import Prompt, artifact_paths, load_prompts, probe_of, require_video_path


def load_votes(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    votes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            votes.append(json.loads(line))
    return votes


async def run_pairwise(
    cfg: Config,
    limit: int | None = None,
    only_models: list[str] | None = None,
    dry_run: bool = False,
    max_calls: int | None = None,
) -> dict[str, Any]:
    prompts = load_prompts(cfg.prompts_path)
    if limit is not None:
        prompts = prompts[:limit]
    model_names = [m.name for m in cfg.models if not only_models or m.name in only_models]
    paths = artifact_paths(cfg)
    summary: dict[str, Any] = {
        "planned": 0,
        "new_votes": 0,
        "existing": 0,
        "failed": 0,
        "remaining": 0,
        "judge_calls": 0,
        "cost_estimate": 0.0,
        "errors": [],
        "connected": True,
    }

    existing = load_votes(paths["votes"])
    valid_existing = [v for v in existing if v.get("fingerprint") == score_fingerprint(v.get("prompt", ""), cfg)]
    seen = {(v["prompt_id"], v["model_a"], v["model_b"]) for v in valid_existing}
    summary["existing"] = len(existing)

    with Cache(paths["cache"]) as cache:
        gens = _load_generations(cache, model_names)
        pairs = plan_pairs(
            prompts,
            model_names,
            gens,
            seen,
            valid_existing,
            cfg.run.pairwise_max_pairs_per_prompt,
            cfg.run.seed,
        )
        summary["planned"] = len(pairs)
        summary["judge_calls"] = len(pairs) * cfg.judge.repeats
        if cfg.judge.price_per_call:
            summary["cost_estimate"] = round(float(cfg.judge.price_per_call) * summary["judge_calls"], 4)
        if dry_run or not pairs:
            return summary

        pairs = _apply_cap(pairs, cfg, max_calls, summary)
        if not pairs:
            return summary
        for p, ma, mb, _sw in pairs:
            require_ffmpeg_for(require_video_path(gens[(ma, p.id)]))
            require_ffmpeg_for(require_video_path(gens[(mb, p.id)]))

        judge = build_judge(cfg.judge)
        sem = asyncio.Semaphore(max(1, min(cfg.run.concurrency, cfg.judge.max_concurrency or cfg.run.concurrency)))

        async def _one(p: Prompt, ma: str, mb: str, swap: bool) -> None:
            async with sem:
                await _battle_one(cfg, judge, gens, p, ma, mb, swap, paths, summary)

        try:
            await asyncio.gather(*[_one(p, ma, mb, sw) for p, ma, mb, sw in pairs])
        finally:
            await judge.aclose()

    current = _current_votes(cfg, paths)
    if current:
        summary["connected"] = is_connected(current)
    return summary


def _load_generations(cache: Cache, model_names: list[str]) -> dict[tuple[str, str], Generation]:
    gens: dict[tuple[str, str], Generation] = {}
    for g in cache.list(status="ok"):
        if g.model in model_names and g.video_path and Path(g.video_path).exists():
            gens[(g.model, g.prompt_id)] = g
    return gens


def _apply_cap(pairs: list[tuple[Prompt, str, str, bool]], cfg: Config, max_calls: int | None, summary):
    effective_cap = max_calls if max_calls is not None else cfg.run.max_battle_calls
    if effective_cap is None:
        return pairs
    cap = max(0, int(effective_cap))
    summary["remaining"] = max(0, len(pairs) - cap)
    return pairs[:cap]


def _current_votes(cfg: Config, paths) -> list[dict[str, Any]]:
    return [
        v
        for v in load_votes(paths["votes"])
        if v.get("fingerprint") == score_fingerprint(v.get("prompt", ""), cfg)
    ]


async def _battle_one(cfg, judge, gens, p: Prompt, ma: str, mb: str, swap: bool, paths, summary) -> None:
    ga, gb = gens[(ma, p.id)], gens[(mb, p.id)]
    first_model, second_model = (mb, ma) if swap else (ma, mb)
    first_gen, second_gen = (gb, ga) if swap else (ga, gb)
    try:
        res = await judge.compare(
            require_video_path(first_gen),
            require_video_path(second_gen),
            p.prompt,
            probe_of(first_gen),
            probe_of(second_gen),
        )
        winner_model = {"A": first_model, "B": second_model}.get(res.winner, "tie")
        outcome = "A" if winner_model == ma else ("B" if winner_model == mb else "tie")
        vote = {
            "prompt_id": p.id,
            "prompt": p.prompt,
            "use_case": p.use_case,
            "capability": p.capability,
            "model_a": ma,
            "model_b": mb,
            "winner": outcome,
            "presentation": {"first": first_model, "second": second_model},
            "fingerprint": score_fingerprint(p.prompt, cfg),
            "repeat_winners": res.raw.get("winners") if isinstance(res.raw, dict) else None,
            "rationale": res.rationale,
            "ts": time.time(),
        }
        with paths["votes"].open("a", encoding="utf-8") as f:
            f.write(json.dumps(vote, ensure_ascii=False) + "\n")
        summary["new_votes"] += 1
    except Exception as e:  # noqa: BLE001
        summary["failed"] += 1
        summary["errors"].append({"prompt_id": p.id, "model_a": ma, "model_b": mb, "error": str(e)})
