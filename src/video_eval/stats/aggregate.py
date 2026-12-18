"""Pointwise score aggregation with bootstrap confidence intervals."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..judges.scheme import DIMENSIONS


def bootstrap_mean_ci(
    values: list[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean. Returns (low, high)."""
    if not values:
        return (float("nan"), float("nan"))
    arr = np.asarray(values, dtype=float)
    if len(arr) == 1 or np.allclose(arr, arr[0]):
        m = float(arr.mean())
        return (m, m)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (round(float(lo), 3), round(float(hi), 3))


def aggregate_scores(
    records: list[dict[str, Any]],
    models: list[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Aggregate pointwise score records into a leaderboard.

    Each record: {"model": str, "prompt_id": str, "scores": {dim: float|null}, "overall": float|null,
                  "use_case": str?, "capability": str?}
    """
    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_model.setdefault(r["model"], []).append(r)

    names = models if models is not None else sorted(by_model)
    rows: list[dict[str, Any]] = []
    for name in names:
        recs = by_model.get(name, [])
        overall_vals = [float(r["overall"]) for r in recs if r.get("overall") is not None]
        dim_rows: dict[str, dict[str, float | None]] = {}
        for dim in DIMENSIONS:
            vals = [
                float(r["scores"][dim])
                for r in recs
                if isinstance(r.get("scores"), dict) and r["scores"].get(dim) is not None
            ]
            if vals:
                lo, hi = bootstrap_mean_ci(vals, n_boot=n_boot, seed=seed)
                dim_rows[dim] = {"mean": round(float(np.mean(vals)), 3), "ci_low": lo, "ci_high": hi, "n": len(vals)}
            else:
                dim_rows[dim] = {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
        if overall_vals:
            lo, hi = bootstrap_mean_ci(overall_vals, n_boot=n_boot, seed=seed)
            overall = {"mean": round(float(np.mean(overall_vals)), 3), "ci_low": lo, "ci_high": hi, "n": len(overall_vals)}
        else:
            overall = {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
        rows.append({"model": name, "n": len(recs), "overall": overall, "dimensions": dim_rows})

    # rank by overall mean (None last)
    rows.sort(key=lambda r: (r["overall"]["mean"] is None, -(r["overall"]["mean"] or 0.0), r["model"]))
    for i, r in enumerate(rows, start=1):
        r["rank"] = i if r["overall"]["mean"] is not None else None
    return rows


def aggregate_by_group(
    records: list[dict[str, Any]],
    group_key: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Break down pointwise scores by a prompt metadata field (use_case/capability)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        g = r.get(group_key)
        if g:
            groups.setdefault(str(g), []).append(r)
    return {
        g: aggregate_scores(recs, n_boot=n_boot, seed=seed)
        for g, recs in sorted(groups.items())
    }
