"""Aggregate per-model technical probe statistics for reports."""

from __future__ import annotations

from typing import Any

from ..cache import Cache
from ..config import Config
from .state import probe_of


def probe_summary(cfg: Config, paths: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Cache(paths["cache"]) as cache:
        for m in cfg.models:
            gens = cache.list(model=m.name)
            ok = [g for g in gens if g.status == "ok"]
            failed = [g for g in gens if g.status == "error"]
            rows.append(_row(m.name, ok, len(failed)))
    return rows


def _row(model: str, ok_gens, failed: int) -> dict[str, Any]:
    probes = [probe_of(g) for g in ok_gens]
    durations = [p["duration"] for p in probes if p.get("duration")]
    widths = [p["width"] for p in probes if p.get("width")]
    elapsed = [
        float(g.meta["elapsed_s"])
        for g in ok_gens
        if isinstance(g.meta, dict) and g.meta.get("elapsed_s") is not None
    ]
    n = len(probes)
    return {
        "model": model,
        "generated": len(ok_gens),
        "failed": failed,
        "avg_duration": round(sum(durations) / len(durations), 2) if durations else None,
        "avg_width": round(sum(widths) / len(widths), 1) if widths else None,
        "has_audio_ratio": round(sum(1 for p in probes if p.get("has_audio")) / n, 2) if n else None,
        "avg_black_ratio": round(sum(float(p.get("black_ratio") or 0) for p in probes) / n, 3) if n else None,
        "avg_freeze_ratio": round(sum(float(p.get("freeze_ratio") or 0) for p in probes) / n, 3) if n else None,
        "avg_generation_s": round(sum(elapsed) / len(elapsed), 2) if elapsed else None,
    }
