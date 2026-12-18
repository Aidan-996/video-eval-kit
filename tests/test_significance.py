from __future__ import annotations

from video_eval.stats.reliability import build_reliability, pointwise_repeat_stats, vote_repeat_stats
from video_eval.stats.significance import pairwise_significance, pointwise_significance


def test_pairwise_significance_detects_clear_difference():
    votes = []
    for p in range(4):
        for _ in range(7):
            votes.append({"prompt_id": f"p{p}", "model_a": "a", "model_b": "b", "winner": "A"})
        for _ in range(3):
            votes.append({"prompt_id": f"p{p}", "model_a": "a", "model_b": "b", "winner": "B"})
    rows = pairwise_significance(votes, n_boot=100, seed=1)
    assert len(rows) == 1
    row = rows[0]
    assert row["diff"] > 0
    assert row["significant"] is True
    assert row["p_a_better"] > 0.9


def test_pointwise_significance_paired():
    records = []
    for p in range(5):
        records.append({"model": "a", "prompt_id": f"p{p}", "overall": 8.0})
        records.append({"model": "b", "prompt_id": f"p{p}", "overall": 5.0})
    rows = pointwise_significance(records, models=["a", "b"], n_boot=100, seed=1)
    assert len(rows) == 1
    assert rows[0]["diff"] == 3.0
    assert rows[0]["significant"] is True
    assert rows[0]["n_pairs"] == 5


def test_reliability_metrics():
    records = [
        {"overall": 7.0, "repeat_scores": [{"physics": 5.0}, {"physics": 7.0}]},
        {"overall": 7.0, "repeat_scores": []},
    ]
    stats = pointwise_repeat_stats(records)
    assert stats["videos_with_repeats"] == 1
    assert stats["avg_overall_std"] is not None and stats["avg_overall_std"] > 0

    votes = [
        {"repeat_winners": ["A", "A", "B"]},
        {"repeat_winners": ["tie", "tie"]},
        {"repeat_winners": None},
    ]
    vs = vote_repeat_stats(votes)
    assert vs["votes_with_repeats"] == 2
    assert vs["avg_majority_agreement"] == 0.833

    rel = build_reliability(records, votes)
    assert set(rel) == {"pointwise", "pairwise"}
