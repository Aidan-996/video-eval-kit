from __future__ import annotations

import math

import pytest

from video_eval.stats.bradley_terry import fit_elo, is_connected


def _votes(a: str, b: str, a_wins: int, b_wins: int, ties: int = 0):
    out = []
    out += [{"model_a": a, "model_b": b, "winner": "A"} for _ in range(a_wins)]
    out += [{"model_a": a, "model_b": b, "winner": "B"} for _ in range(b_wins)]
    out += [{"model_a": a, "model_b": b, "winner": "tie"} for _ in range(ties)]
    return out


def test_fit_elo_orders_models():
    votes = (
        _votes("a", "b", 70, 30)
        + _votes("b", "c", 70, 30)
        + _votes("a", "c", 80, 20)
    )
    rows = fit_elo(votes, anchor="a", n_boot=50, seed=1)
    assert [r["model"] for r in rows] == ["a", "b", "c"]
    assert [r["rank"] for r in rows] == [1, 2, 3]
    # anchor fixed at 1000
    assert rows[0]["score"] == pytest.approx(1000.0, abs=0.11)
    assert rows[1]["score"] > rows[2]["score"]
    assert rows[0]["ci_low"] <= rows[0]["score"] <= rows[0]["ci_high"]


def test_elo_matches_logistic_ratio():
    # no ties, 2 models: p_a / p_b = wins odds (with 0.5 pseudocount smoothing)
    votes = _votes("a", "b", 75, 25)
    rows = fit_elo(votes, anchor="a", n_boot=20, seed=1)
    b = next(r for r in rows if r["model"] == "b")
    expected = 1000 + 400 * math.log10((25 + 0.5) / (75 + 0.5))
    assert b["score"] == pytest.approx(expected, abs=0.5)


def test_ties_count_as_half_win():
    votes = _votes("a", "b", 0, 0, ties=40)
    rows = fit_elo(votes, anchor="a", n_boot=10, seed=1)
    assert rows[0]["score"] == pytest.approx(rows[1]["score"], abs=0.5)
    assert rows[0]["ties"] + rows[1]["ties"] == 80


def test_disconnected_and_empty():
    assert fit_elo([], n_boot=10) == []
    assert is_connected(_votes("a", "b", 1, 0))
    assert not is_connected(_votes("a", "b", 1, 0) + [{"model_a": "c", "model_b": "d", "winner": "A"}])


def test_rank_interval_contains_point_rank():
    votes = _votes("a", "b", 60, 40) + _votes("b", "c", 60, 40) + _votes("a", "c", 55, 45)
    rows = fit_elo(votes, anchor=None, n_boot=60, seed=7)
    for r in rows:
        assert r["rank_low"] <= r["rank"] <= r["rank_high"]
        assert 1 <= r["rank_low"] <= len(rows)
