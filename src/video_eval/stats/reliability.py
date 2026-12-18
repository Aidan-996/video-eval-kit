"""Judge reliability metrics derived from repeated samples."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..judges.scheme import weighted_overall


def pointwise_repeat_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    stds: list[float] = []
    for r in records:
        repeats = r.get("repeat_scores") or []
        if not isinstance(repeats, list) or len(repeats) < 2:
            continue
        vals = []
        for s in repeats:
            ov = weighted_overall(s) if isinstance(s, dict) else None
            if ov is not None:
                vals.append(float(ov))
        if len(vals) >= 2:
            stds.append(float(np.std(vals)))
    return {
        "videos_with_repeats": len(stds),
        "avg_overall_std": round(float(np.mean(stds)), 3) if stds else None,
    }


def vote_repeat_stats(votes: list[dict[str, Any]]) -> dict[str, Any]:
    agreements: list[float] = []
    for v in votes:
        winners = v.get("repeat_winners")
        if not isinstance(winners, list) or len(winners) < 2:
            continue
        counts = {k: winners.count(k) for k in set(winners)}
        agreements.append(max(counts.values()) / len(winners))
    return {
        "votes_with_repeats": len(agreements),
        "avg_majority_agreement": round(float(np.mean(agreements)), 3) if agreements else None,
    }


def build_reliability(score_records: list[dict[str, Any]], votes: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pointwise": pointwise_repeat_stats(score_records),
        "pairwise": vote_repeat_stats(votes),
    }
