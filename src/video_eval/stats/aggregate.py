"""Pointwise score aggregation with cluster-bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..judges.scheme import DIMENSIONS


def bootstrap_mean_ci(
    values: list[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean (i.i.d. resampling)."""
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


def cluster_bootstrap_ci(
    clusters: list[list[float]],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI resampling whole clusters (e.g. prompts).

    Scores of different videos from the same prompt are correlated; resampling
    prompts instead of individual scores gives honest uncertainty intervals.
    """
    clusters = [c for c in clusters if c]
    if not clusters:
        return (float("nan"), float("nan"))
    arrays = [np.asarray(c, dtype=float) for c in clusters]
    all_vals = np.concatenate(arrays)
    point = float(all_vals.mean())
    if len(arrays) <= 1 or np.allclose(all_vals, all_vals[0]):
        return (round(point, 3), round(point, 3))
    rng = np.random.default_rng(seed)
    k = len(arrays)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, k, size=k)
        means[b] = np.concatenate([arrays[j] for j in idx]).mean()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (round(min(float(lo), point), 3), round(max(float(hi), point), 3))


def _clusters_for(recs: list[dict[str, Any]], getter: Callable[[dict[str, Any]], Any]) -> list[list[float]]:
    groups: dict[str, list[float]] = {}
    for i, r in enumerate(recs):
        v = getter(r)
        if v is None:
            continue
        cid = str(r.get("prompt_id", f"__row_{i}"))
        groups.setdefault(cid, []).append(float(v))
    return list(groups.values())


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

    def overall_getter(r: dict[str, Any]) -> Any:
        return r.get("overall")

    def dim_getter(dim: str) -> Callable[[dict[str, Any]], Any]:
        def _get(r: dict[str, Any]) -> Any:
            scores = r.get("scores")
            return scores.get(dim) if isinstance(scores, dict) else None

        return _get

    names = models if models is not None else sorted(by_model)
    rows: list[dict[str, Any]] = []
    for name in names:
        recs = by_model.get(name, [])
        overall_clusters = _clusters_for(recs, overall_getter)
        overall_vals = [v for c in overall_clusters for v in c]
        dim_rows: dict[str, dict[str, float | None]] = {}
        for dim in DIMENSIONS:
            clusters = _clusters_for(recs, dim_getter(dim))
            vals = [v for c in clusters for v in c]
            if vals:
                lo, hi = cluster_bootstrap_ci(clusters, n_boot=n_boot, seed=seed)
                dim_rows[dim] = {"mean": round(float(np.mean(vals)), 3), "ci_low": lo, "ci_high": hi, "n": len(vals)}
            else:
                empty: dict[str, float | None] = {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
                dim_rows[dim] = empty
        if overall_vals:
            lo, hi = cluster_bootstrap_ci(overall_clusters, n_boot=n_boot, seed=seed)
            overall: dict[str, float | None] = {
                "mean": round(float(np.mean(overall_vals)), 3),
                "ci_low": lo,
                "ci_high": hi,
                "n": len(overall_vals),
            }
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
