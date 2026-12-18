from __future__ import annotations

import math

from video_eval.stats.aggregate import aggregate_by_group, aggregate_scores, bootstrap_mean_ci


def test_bootstrap_ci_brackets_mean_and_constant():
    lo, hi = bootstrap_mean_ci([5.0, 6.0, 7.0, 5.5, 6.5], n_boot=500, seed=1)
    assert lo <= 6.0 <= hi
    assert lo < hi
    assert bootstrap_mean_ci([7.0, 7.0, 7.0]) == (7.0, 7.0)


def test_aggregate_skips_nulls_and_ranks():
    records = [
        {"model": "m1", "prompt_id": "p1", "overall": 8.0, "scores": {"physics": 8.0, "audio_sync": None}, "use_case": "Film"},
        {"model": "m1", "prompt_id": "p2", "overall": 7.0, "scores": {"physics": 6.0, "audio_sync": None}, "use_case": "Film"},
        {"model": "m2", "prompt_id": "p1", "overall": 5.0, "scores": {"physics": 5.0, "audio_sync": 4.0}, "use_case": "Film"},
    ]
    rows = aggregate_scores(records, models=["m1", "m2"], n_boot=100, seed=1)
    assert rows[0]["model"] == "m1"
    assert rows[0]["overall"]["mean"] == 7.5
    assert rows[0]["dimensions"]["physics"]["n"] == 2
    assert rows[0]["dimensions"]["audio_sync"]["mean"] is None
    assert rows[1]["overall"]["mean"] == 5.0

    groups = aggregate_by_group(records, "use_case", n_boot=50, seed=1)
    assert list(groups) == ["Film"]
