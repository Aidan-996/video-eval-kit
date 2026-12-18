"""Orchestration: generation, pointwise scoring, pairwise battles, ranking."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters import build_adapter
from .cache import Cache, Generation, make_key
from .config import Config
from .judges import build_judge
from .judges.frames import require_ffmpeg_for
from .judges.scheme import DIMENSIONS
from .probes import probe as media_probe
from .stats.aggregate import aggregate_by_group, aggregate_scores
from .stats.bradley_terry import fit_elo, is_connected


@dataclass
class Prompt:
    id: str
    prompt: str
    use_case: str = ""
    capability: str = ""


def load_prompts(path: Path) -> list[Prompt]:
    prompts: list[Prompt] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            obj = json.loads(line)
            prompts.append(
                Prompt(
                    id=str(obj["id"]),
                    prompt=str(obj["prompt"]),
                    use_case=str(obj.get("use_case", "")),
                    capability=str(obj.get("capability", "")),
                )
            )
    ids = [p.id for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prompt ids in prompts file")
    return prompts


def _paths(cfg: Config) -> dict[str, Path]:
    out = cfg.output_path
    return {
        "out": out,
        "cache": out / "cache.sqlite",
        "videos": out / "videos",
        "scores": out / "scores",
        "votes": out / "votes.jsonl",
        "report_json": out / "report.json",
    }


def _stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _hash16(obj: Any) -> str:
    return hashlib.sha256(_stable_json(obj).encode("utf-8")).hexdigest()[:16]


def _file_sha(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return None


def adapter_fingerprint(model_cfg) -> str:
    """Fingerprint of the adapter config so changing endpoint/body invalidates cache."""
    payload = {
        "adapter": model_cfg.adapter,
        "endpoint": model_cfg.endpoint,
        "method": model_cfg.method,
        "params": model_cfg.params,
        "headers": model_cfg.headers,
        "body": model_cfg.body,
        "body_format": model_cfg.body_format,
        "files": {k: {"path": v, "sha": _file_sha(v)} for k, v in model_cfg.files.items()},
        "response_mode": model_cfg.response_mode,
        "id_path": model_cfg.id_path,
        "result_path": model_cfg.result_path,
        "result_encoding": model_cfg.result_encoding,
        "download_headers": model_cfg.download_headers,
        "poll": model_cfg.poll.model_dump() if model_cfg.poll else None,
    }
    return _hash16(payload)


def judge_fingerprint(cfg: Config) -> str:
    j = cfg.judge
    return _hash16(
        {
            "type": j.type,
            "base_url": j.base_url,
            "model": j.model,
            "frames": j.frames,
            "frame_width": j.frame_width,
            "temperature": j.temperature,
            "repeats": j.repeats,
        }
    )


def score_fingerprint(prompt: str, cfg: Config) -> str:
    """Fingerprint tying a score/vote to the prompt text and judge config."""
    return _hash16({"prompt": prompt, "judge": judge_fingerprint(cfg)})


def _gen_params(cfg: Config, model_cfg=None) -> dict[str, Any]:
    params: dict[str, Any] = {"duration": cfg.run.duration, "aspect_ratio": cfg.run.aspect_ratio}
    if model_cfg is not None:
        params["adapter"] = adapter_fingerprint(model_cfg)
    return params


def _probe_of(gen: Generation) -> dict[str, Any]:
    p = gen.meta.get("probe") if isinstance(gen.meta, dict) else None
    return p if isinstance(p, dict) else {}


def _require_video_path(gen: Generation) -> Path:
    if not gen.video_path:
        raise RuntimeError(f"generation {gen.model}/{gen.prompt_id} has no video_path")
    return Path(gen.video_path)


# --------------------------------------------------------------------------- #
# 1. Generation
# --------------------------------------------------------------------------- #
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
    paths = _paths(cfg)
    summary: dict[str, Any] = {"planned": 0, "generated": 0, "skipped": 0, "failed": 0, "errors": [], "cost_estimate": 0.0}

    with Cache(paths["cache"]) as cache:
        pending: list[tuple[Any, Prompt, str]] = []
        for m in models:
            m_params = _gen_params(cfg, m)
            for p in prompts:
                key = make_key(m.name, p.id, p.prompt, m_params)
                existing = cache.get(key)
                if existing and existing.status == "ok" and existing.video_path and Path(existing.video_path).exists():
                    summary["skipped"] += 1
                    continue
                pending.append((m, p, key))

        summary["planned"] = len(pending)
        for m, _p, _k in pending:
            if m.price_per_minute:
                summary["cost_estimate"] += float(m.price_per_minute) * cfg.run.duration / 60.0
        summary["cost_estimate"] = round(summary["cost_estimate"], 4)
        if dry_run or not pending:
            return summary

        sem = asyncio.Semaphore(max(1, cfg.run.concurrency))
        provider_sems: dict[str, asyncio.Semaphore] = {}
        for m in models:
            prov = m.provider or m.name
            if prov not in provider_sems:
                limit = int(cfg.run.provider_concurrency.get(prov, cfg.run.concurrency))
                provider_sems[prov] = asyncio.Semaphore(max(1, limit))
        clients: dict[str, Any] = {}

        async def _one(m, p: Prompt, key: str) -> None:
            prov = m.provider or m.name
            async with provider_sems[prov]:
                async with sem:
                    adapter = clients.get(m.name)
                    if adapter is None:
                        adapter = build_adapter(m, timeout=cfg.run.request_timeout)
                        clients[m.name] = adapter
                    out_dir = paths["videos"] / m.name
                    last_err: Exception | None = None
                    for attempt in range(cfg.run.retries + 1):
                        try:
                            result = await adapter.generate(p.prompt, out_dir, p.id, _gen_params(cfg, m))
                            probe_data = await asyncio.to_thread(media_probe, result.video_path)
                            meta = {"adapter_meta": result.meta, "probe": probe_data,
                                    "use_case": p.use_case, "capability": p.capability}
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

        await asyncio.gather(*[_one(m, p, k) for m, p, k in pending])
        for a in clients.values():
            await a.aclose()
    return summary


# --------------------------------------------------------------------------- #
# 2. Pointwise scoring
# --------------------------------------------------------------------------- #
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
    paths = _paths(cfg)
    summary: dict[str, Any] = {
        "planned": 0,
        "scored": 0,
        "skipped": 0,
        "failed": 0,
        "remaining": 0,
        "cost_estimate": 0.0,
        "errors": [],
    }

    with Cache(paths["cache"]) as cache:
        jobs: list[Generation] = []
        for m in models:
            for gen in cache.list(model=m.name, status="ok"):
                if gen.prompt_id not in prompts or not gen.video_path or not Path(gen.video_path).exists():
                    continue
                out_file = paths["scores"] / m.name / f"{gen.prompt_id}.json"
                if out_file.exists() and not force:
                    try:
                        cached = json.loads(out_file.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError):
                        cached = {}
                    if cached.get("fingerprint") == score_fingerprint(gen.prompt, cfg):
                        summary["skipped"] += 1
                        continue
                jobs.append(gen)

        summary["planned"] = len(jobs)
        summary["judge_calls"] = len(jobs) * cfg.judge.repeats
        if cfg.judge.price_per_call:
            summary["cost_estimate"] = round(float(cfg.judge.price_per_call) * summary["judge_calls"], 4)
        if dry_run or not jobs:
            return summary

        effective_cap = max_calls if max_calls is not None else cfg.run.max_score_calls
        if effective_cap is not None:
            effective_cap = max(0, int(effective_cap))
            summary["remaining"] = max(0, len(jobs) - effective_cap)
            jobs = jobs[:effective_cap]
        if not jobs:
            return summary

        # fail fast before spending judge API calls if videos can't be decoded
        for gen in jobs:
            require_ffmpeg_for(_require_video_path(gen))

        judge = build_judge(cfg.judge)
        judge_limit = cfg.judge.max_concurrency or cfg.run.concurrency
        sem = asyncio.Semaphore(max(1, min(cfg.run.concurrency, judge_limit)))

        async def _one(gen: Generation) -> None:
            async with sem:
                pr = prompts[gen.prompt_id]
                try:
                    res = await judge.score(_require_video_path(gen), gen.prompt, _probe_of(gen))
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
                        "rationale": res.rationale,
                        "raw": res.raw,
                    }
                    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                    summary["scored"] += 1
                except Exception as e:  # noqa: BLE001
                    summary["failed"] += 1
                    summary["errors"].append({"model": gen.model, "prompt_id": gen.prompt_id, "error": str(e)})

        try:
            await asyncio.gather(*[_one(g) for g in jobs])
        finally:
            await judge.aclose()
    return summary


# --------------------------------------------------------------------------- #
# 3. Pairwise battles -> votes
# --------------------------------------------------------------------------- #
def _plan_pairs(
    prompts: list[Prompt],
    model_names: list[str],
    gens: dict[tuple[str, str], Generation],
    seen: set[tuple[str, str, str]],
    existing_votes: list[dict[str, Any]],
    max_pairs: int,
    seed: int,
) -> list[tuple[Prompt, str, str, bool]]:
    """Pick pairs per prompt, prioritising pairs that connect model components.

    Existing comparisons (same fingerprint) union components first; a
    spanning-forest pass then fills disconnected slots before random fill, so
    the Elo comparison graph stays connected whenever the prompt/quotas allow.
    """
    parent = {m: m for m in model_names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    for v in existing_votes:
        a, b = v.get("model_a"), v.get("model_b")
        if a in parent and b in parent:
            union(a, b)

    combos: dict[str, list[tuple[str, str]]] = {}
    for p in prompts:
        available = sorted(m for m in model_names if (m, p.id) in gens)
        c = [(a, b) for i, a in enumerate(available) for b in available[i + 1 :]]
        c = [pair for pair in c if (p.id, pair[0], pair[1]) not in seen]
        rng = random.Random(f"{seed}|{p.id}")
        rng.shuffle(c)
        combos[p.id] = c

    quota = {p.id: max(0, int(max_pairs)) for p in prompts}
    chosen: dict[str, list[tuple[str, str]]] = {p.id: [] for p in prompts}
    remaining = {pid: list(c) for pid, c in combos.items()}

    # pass 1: greedily connect components across prompts
    progress = True
    while progress:
        progress = False
        for p in prompts:
            if quota[p.id] <= 0 or not remaining[p.id]:
                continue
            for i, (a, b) in enumerate(remaining[p.id]):
                if find(a) != find(b):
                    union(a, b)
                    chosen[p.id].append((a, b))
                    remaining[p.id].pop(i)
                    quota[p.id] -= 1
                    progress = True
                    break

    # pass 2: fill remaining quotas with random (already shuffled) pairs
    for p in prompts:
        while quota[p.id] > 0 and remaining[p.id]:
            chosen[p.id].append(remaining[p.id].pop(0))
            quota[p.id] -= 1

    rng_master = random.Random(seed)
    pairs: list[tuple[Prompt, str, str, bool]] = []
    for p in prompts:
        for a, b in chosen[p.id]:
            pairs.append((p, a, b, rng_master.random() < 0.5))
    return pairs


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
    paths = _paths(cfg)
    summary: dict[str, Any] = {
        "planned": 0,
        "new_votes": 0,
        "existing": 0,
        "failed": 0,
        "remaining": 0,
        "cost_estimate": 0.0,
        "errors": [],
        "connected": True,
    }

    existing = load_votes(paths["votes"])
    valid_existing = [
        v for v in existing if v.get("fingerprint") == score_fingerprint(v.get("prompt", ""), cfg)
    ]
    seen = {(v["prompt_id"], v["model_a"], v["model_b"]) for v in valid_existing}
    summary["existing"] = len(existing)

    with Cache(paths["cache"]) as cache:
        gens: dict[tuple[str, str], Generation] = {}
        for g in cache.list(status="ok"):
            if g.model in model_names and g.video_path and Path(g.video_path).exists():
                gens[(g.model, g.prompt_id)] = g

        pairs = _plan_pairs(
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

        effective_cap = max_calls if max_calls is not None else cfg.run.max_battle_calls
        if effective_cap is not None:
            effective_cap = max(0, int(effective_cap))
            summary["remaining"] = max(0, len(pairs) - effective_cap)
            pairs = pairs[:effective_cap]
        if not pairs:
            return summary

        # fail fast before spending judge API calls if videos can't be decoded
        for p, ma, mb, _sw in pairs:
            require_ffmpeg_for(_require_video_path(gens[(ma, p.id)]))
            require_ffmpeg_for(_require_video_path(gens[(mb, p.id)]))

        judge = build_judge(cfg.judge)
        judge_limit = cfg.judge.max_concurrency or cfg.run.concurrency
        sem = asyncio.Semaphore(max(1, min(cfg.run.concurrency, judge_limit)))
        new_votes: list[dict[str, Any]] = []

        async def _one(p: Prompt, ma: str, mb: str, swap: bool) -> None:
            async with sem:
                ga, gb = gens[(ma, p.id)], gens[(mb, p.id)]
                if swap:
                    first_model, second_model = mb, ma
                    first_gen, second_gen = gb, ga
                else:
                    first_model, second_model = ma, mb
                    first_gen, second_gen = ga, gb
                try:
                    res = await judge.compare(
                        _require_video_path(first_gen),
                        _require_video_path(second_gen),
                        p.prompt,
                        _probe_of(first_gen),
                        _probe_of(second_gen),
                    )
                    if res.winner == "A":
                        winner_model = first_model
                    elif res.winner == "B":
                        winner_model = second_model
                    else:
                        winner_model = "tie"
                    if winner_model == ma:
                        outcome = "A"
                    elif winner_model == mb:
                        outcome = "B"
                    else:
                        outcome = "tie"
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
                        "rationale": res.rationale,
                        "ts": time.time(),
                    }
                    new_votes.append(vote)
                    with paths["votes"].open("a", encoding="utf-8") as f:
                        f.write(json.dumps(vote, ensure_ascii=False) + "\n")
                    summary["new_votes"] += 1
                except Exception as e:  # noqa: BLE001
                    summary["failed"] += 1
                    summary["errors"].append({"prompt_id": p.id, "model_a": ma, "model_b": mb, "error": str(e)})

        try:
            await asyncio.gather(*[_one(p, ma, mb, sw) for p, ma, mb, sw in pairs])
        finally:
            await judge.aclose()

    all_votes = [v for v in load_votes(paths["votes"]) if v.get("fingerprint") == score_fingerprint(v.get("prompt", ""), cfg)]
    if all_votes:
        summary["connected"] = is_connected(all_votes)
    return summary


# --------------------------------------------------------------------------- #
# 4. Ranking / report data
# --------------------------------------------------------------------------- #
def load_score_records(cfg: Config) -> list[dict[str, Any]]:
    paths = _paths(cfg)
    records: list[dict[str, Any]] = []
    if not paths["scores"].exists():
        return records
    for f in sorted(paths["scores"].rglob("*.json")):
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        # ignore scores produced with a different prompt text or judge config
        if rec.get("fingerprint") != score_fingerprint(rec.get("prompt", ""), cfg):
            continue
        records.append(rec)
    return records


def build_report(cfg: Config) -> dict[str, Any]:
    paths = _paths(cfg)
    model_names = [m.name for m in cfg.models]

    # probe summary & failure counts
    probe_rows: list[dict[str, Any]] = []
    with Cache(paths["cache"]) as cache:
        for m in cfg.models:
            gens = cache.list(model=m.name)
            ok = [g for g in gens if g.status == "ok"]
            failed = [g for g in gens if g.status == "error"]
            probes = [_probe_of(g) for g in ok]
            durations = [p["duration"] for p in probes if p.get("duration")]
            widths = [p["width"] for p in probes if p.get("width")]
            probe_rows.append(
                {
                    "model": m.name,
                    "generated": len(ok),
                    "failed": len(failed),
                    "avg_duration": round(sum(durations) / len(durations), 2) if durations else None,
                    "avg_width": round(sum(widths) / len(widths), 1) if widths else None,
                    "has_audio_ratio": round(sum(1 for p in probes if p.get("has_audio")) / len(probes), 2)
                    if probes
                    else None,
                    "avg_black_ratio": round(sum(float(p.get("black_ratio") or 0) for p in probes) / len(probes), 3)
                    if probes
                    else None,
                    "avg_freeze_ratio": round(sum(float(p.get("freeze_ratio") or 0) for p in probes) / len(probes), 3)
                    if probes
                    else None,
                }
            )

    score_records = load_score_records(cfg)
    pointwise = aggregate_scores(
        score_records, models=model_names, n_boot=cfg.run.n_boot, seed=cfg.run.seed
    )
    by_use_case = aggregate_by_group(
        score_records, "use_case", n_boot=cfg.run.n_boot, seed=cfg.run.seed
    )
    by_capability = aggregate_by_group(
        score_records, "capability", n_boot=cfg.run.n_boot, seed=cfg.run.seed
    )

    votes = [
        v
        for v in load_votes(paths["votes"])
        if v.get("fingerprint") == score_fingerprint(v.get("prompt", ""), cfg)
    ]
    pairwise = fit_elo(
        votes,
        anchor=cfg.run.elo_anchor,
        n_boot=cfg.run.n_boot,
        seed=cfg.run.seed,
    )
    pairwise_connected = is_connected(votes) if votes else None

    return {
        "generated_at": time.time(),
        "models": model_names,
        "dimensions": {k: {"label": v[0], "weight": v[2]} for k, v in DIMENSIONS.items()},
        "probes": probe_rows,
        "pointwise": pointwise,
        "pointwise_by_use_case": by_use_case,
        "pointwise_by_capability": by_capability,
        "pairwise": pairwise,
        "pairwise_connected": pairwise_connected,
        "vote_count": len(votes),
        "score_count": len(score_records),
    }


def write_rank_report(cfg: Config) -> dict[str, Any]:
    from .report import render_html, render_markdown

    paths = _paths(cfg)
    paths["out"].mkdir(parents=True, exist_ok=True)
    report = build_report(cfg)
    paths["report_json"].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (paths["out"] / "leaderboard.md").write_text(render_markdown(report), encoding="utf-8")
    (paths["out"] / "leaderboard.html").write_text(render_html(report), encoding="utf-8")
    return report
