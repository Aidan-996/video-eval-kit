"""Bradley-Terry / Elo fitting for blind pairwise votes.

Implements the Minorization-Maximization (MM) algorithm (Hunter 2004) with
cluster bootstrap confidence intervals (prompts are the resampling clusters),
mirroring how public video leaderboards (Artificial Analysis, LMArena) turn
pairwise votes into rankings.
"""

from __future__ import annotations

from typing import Any

import numpy as np


ELO_SCALE = 400.0
LN10 = float(np.log(10.0))


def _fit_mm(
    models: list[str],
    wins: np.ndarray,
    n_ij: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-9,
    eps: float = 0.5,
) -> np.ndarray:
    """Return Bradley-Terry strength p (geometric mean 1).

    Vectorized MM (minorization-maximization) update; ``eps`` is a
    Laplace/Jeffreys-style pseudocount on wins (0.5) so that models with zero
    wins stay finite and small-sample bootstrap estimates are stable.
    """
    p = np.ones(len(models), dtype=float)
    for _ in range(max_iter):
        # denom_i = sum_j n_ij / (p_i + p_j); diagonal of n_ij is zero
        denom = np.sum(n_ij / (p[:, None] + p[None, :]), axis=1)
        log_p_new = np.log((wins + eps) / np.maximum(denom, 1e-12))
        log_p_new = np.where(np.isfinite(log_p_new), log_p_new, 0.0)
        log_p_new -= log_p_new.mean()
        new_p = np.exp(log_p_new)
        if np.max(np.abs(log_p_new - np.log(p))) < tol:
            p = new_p
            break
        p = new_p
    return p


def _elo_from_p(p: np.ndarray, anchor_idx: int | None, base: float = 1000.0) -> np.ndarray:
    logp = np.log(np.maximum(p, 1e-300))
    if anchor_idx is not None:
        shift = logp[anchor_idx]
    else:
        shift = logp.mean()
    return base + ELO_SCALE / LN10 * (logp - shift)


def _votes_to_arrays(votes: list[dict[str, Any]], models: list[str]):
    idx = {m: i for i, m in enumerate(models)}
    n = len(models)
    wins = np.zeros(n, dtype=float)
    n_ij = np.zeros((n, n), dtype=float)
    for v in votes:
        a, b, w = v["model_a"], v["model_b"], v["winner"]
        if a == b:
            continue
        if a not in idx or b not in idx:
            continue
        i, j = idx[a], idx[b]
        n_ij[i, j] += 1.0
        n_ij[j, i] += 1.0
        if w == "A":
            wins[i] += 1.0
        elif w == "B":
            wins[j] += 1.0
        elif w == "tie":
            wins[i] += 0.5
            wins[j] += 0.5
        else:
            continue
    return wins, n_ij


def fit_elo(
    votes: list[dict[str, Any]],
    anchor: str | None = None,
    n_boot: int = 500,
    seed: int = 42,
    base: float = 1000.0,
) -> list[dict[str, Any]]:
    """Fit Elo scores from pairwise votes.

    votes: [{"model_a": str, "model_b": str, "winner": "A"|"B"|"tie"}, ...]
    anchor: model fixed at `base` (default: mean of all models is `base`).
    Returns rows sorted by score desc with bootstrap 95% CI and rank range.
    """
    clean = [
        v
        for v in votes
        if v.get("model_a") != v.get("model_b") and v.get("winner") in {"A", "B", "tie"}
    ]
    if not clean:
        return []
    models = sorted({v["model_a"] for v in clean} | {v["model_b"] for v in clean})
    anchor_idx = models.index(anchor) if anchor in models else None

    wins, n_ij = _votes_to_arrays(clean, models)
    p = _fit_mm(models, wins, n_ij)
    elos = _elo_from_p(p, anchor_idx, base=base)

    # per-model tally
    wins_t = wins.copy()
    losses = np.zeros(len(models), dtype=float)
    ties = np.zeros(len(models), dtype=float)
    for v in clean:
        a, b, w = v["model_a"], v["model_b"], v["winner"]
        if a not in models or b not in models:
            continue
        ia, ib = models.index(a), models.index(b)
        if w == "A":
            losses[ib] += 1
        elif w == "B":
            losses[ia] += 1
        else:
            ties[ia] += 1
            ties[ib] += 1

    # bootstrap: resample prompts (clusters of votes), not individual votes, so
    # correlated votes from the same prompt/pair don't shrink the CI.
    groups: dict[str, list[dict[str, Any]]] = {}
    for i, v in enumerate(clean):
        cid = str(v.get("prompt_id", f"__vote_{i}"))
        groups.setdefault(cid, []).append(v)
    clusters = list(groups.values())
    rng = np.random.default_rng(seed)
    n_clusters = len(clusters)
    boot_scores = np.zeros((n_boot, len(models)))
    boot_ranks = np.zeros((n_boot, len(models)), dtype=int)
    for b in range(n_boot):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        sample = [v for j in idx for v in clusters[j]]
        bw, bm = _votes_to_arrays(sample, models)
        bp = _fit_mm(models, bw, bm, max_iter=500)
        be = _elo_from_p(bp, anchor_idx, base=base)
        boot_scores[b] = be
        order = np.argsort(-be, kind="stable")
        ranks = np.empty(len(models), dtype=int)
        for pos, mi in enumerate(order, start=1):
            ranks[mi] = pos
        boot_ranks[b] = ranks

    order = np.argsort(-elos, kind="stable")
    rows: list[dict[str, Any]] = []
    for pos, i in enumerate(order, start=1):
        sc = boot_scores[:, i]
        rk = boot_ranks[:, i]
        ci_low = min(float(np.percentile(sc, 2.5)), float(elos[i]))
        ci_high = max(float(np.percentile(sc, 97.5)), float(elos[i]))
        r_low = int(np.ceil(np.percentile(rk, 2.5)))
        r_high = int(np.floor(np.percentile(rk, 97.5)))
        r_low = min(r_low, pos)
        r_high = max(r_high, pos)
        rows.append(
            {
                "model": models[i],
                "rank": pos,
                "score": round(float(elos[i]), 1),
                "ci_low": round(ci_low, 1),
                "ci_high": round(ci_high, 1),
                "rank_low": r_low,
                "rank_high": r_high,
                "wins": int(wins_t[i]),
                "losses": int(losses[i]),
                "ties": int(ties[i]),
                "n_votes": int(round(wins_t[i] + losses[i] + ties[i])),
            }
        )
    return rows


def is_connected(votes: list[dict[str, Any]]) -> bool:
    """Whether the comparison graph over models is connected (BT needs it)."""
    models = {v["model_a"] for v in votes} | {v["model_b"] for v in votes}
    if len(models) <= 1:
        return True
    adj: dict[str, set[str]] = {m: set() for m in models}
    for v in votes:
        a, b = v["model_a"], v["model_b"]
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    start = next(iter(models))
    seen = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return len(seen) == len(models)
