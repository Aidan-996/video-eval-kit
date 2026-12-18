"""Bootstrap significance tests: Elo differences and paired pointwise differences."""

from __future__ import annotations

from typing import Any

import numpy as np

from .bradley_terry import _elo_from_p, _fit_mm, _votes_to_arrays


def _clean_votes(votes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        v
        for v in votes
        if v.get("model_a") != v.get("model_b") and v.get("winner") in {"A", "B", "tie"}
    ]


def _clusters(votes: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for i, v in enumerate(votes):
        groups.setdefault(str(v.get("prompt_id", f"__vote_{i}")), []).append(v)
    return list(groups.values())


def pairwise_significance(
    votes: list[dict[str, Any]],
    anchor: str | None = None,
    n_boot: int = 500,
    seed: int = 42,
    base: float = 1000.0,
) -> list[dict[str, Any]]:
    clean = _clean_votes(votes)
    if len(clean) < 2:
        return []
    models = sorted({v["model_a"] for v in clean} | {v["model_b"] for v in clean})
    if len(models) < 2:
        return []
    anchor_idx = models.index(anchor) if anchor in models else None
    wins, n_ij = _votes_to_arrays(clean, models)
    elos = _elo_from_p(_fit_mm(models, wins, n_ij), anchor_idx, base=base)

    clusters = _clusters(clean)
    rng = np.random.default_rng(seed)
    boot = np.zeros((n_boot, len(models)))
    for b in range(n_boot):
        idx = rng.integers(0, len(clusters), size=len(clusters))
        sample = [v for j in idx for v in clusters[j]]
        bw, bm = _votes_to_arrays(sample, models)
        boot[b] = _elo_from_p(_fit_mm(models, bw, bm, max_iter=500), anchor_idx, base=base)

    rows: list[dict[str, Any]] = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            diff = float(elos[i] - elos[j])
            diffs = boot[:, i] - boot[:, j]
            lo = min(float(np.percentile(diffs, 2.5)), diff)
            hi = max(float(np.percentile(diffs, 97.5)), diff)
            rows.append(
                {
                    "model_a": models[i],
                    "model_b": models[j],
                    "diff": round(diff, 1),
                    "ci_low": round(lo, 1),
                    "ci_high": round(hi, 1),
                    "p_a_better": round(float(np.mean(diffs > 0)), 3),
                    "significant": bool(lo > 0 or hi < 0),
                }
            )
    rows.sort(key=lambda r: -abs(r["diff"]))
    return rows


def pointwise_significance(
    records: list[dict[str, Any]],
    models: list[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    scores: dict[tuple[str, str], float] = {}
    for r in records:
        if r.get("overall") is None:
            continue
        key = (r["model"], str(r.get("prompt_id", "")))
        scores[key] = float(r["overall"])
    names = models or sorted({m for m, _ in scores})
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            common = sorted({p for m, p in scores if m == a} & {p for m, p in scores if m == b})
            diffs = np.asarray([scores[(a, p)] - scores[(b, p)] for p in common], dtype=float)
            if len(diffs) == 0:
                continue
            point = float(diffs.mean())
            if len(diffs) > 1 and not np.allclose(diffs, diffs[0]):
                idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
                boot = diffs[idx].mean(axis=1)
                lo = min(float(np.percentile(boot, 2.5)), point)
                hi = max(float(np.percentile(boot, 97.5)), point)
                p_a_better = float(np.mean(boot > 0))
            else:
                lo = hi = point
                p_a_better = 1.0 if point > 0 else (0.0 if point < 0 else 0.5)
            rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "diff": round(point, 3),
                    "ci_low": round(lo, 3),
                    "ci_high": round(hi, 3),
                    "p_a_better": round(float(p_a_better), 3),
                    "significant": bool(lo > 0 or hi < 0),
                    "n_pairs": int(len(diffs)),
                }
            )
    rows.sort(key=lambda r: -abs(r["diff"]))
    return rows
