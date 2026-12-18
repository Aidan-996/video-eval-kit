"""Deterministic offline judge for tests and demos.

MockAdapter encodes model quality in the number of GIF frames; this judge
decodes that so the mock leaderboard has a stable, meaningful ordering.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image

from .base import Judge, PairwiseResult, ScoreResult
from .scheme import AUDIO_DIMENSIONS, DIMENSIONS
from .vlm_judge import _weighted


def _level(path: Path) -> int:
    try:
        with Image.open(path) as im:
            n = getattr(im, "n_frames", 1)
            return max(0, min(4, int(n) - 4))
    except Exception:
        return 0


def _jitter(path: Path, dim: str) -> float:
    h = hashlib.sha256(path.read_bytes() + dim.encode()).hexdigest()[:8]
    return (int(h, 16) % 13 - 6) / 10.0  # [-0.6, 0.6]


class MockJudge(Judge):
    async def score(self, video_path: Path, prompt: str, probe: dict[str, Any]) -> ScoreResult:
        lvl = _level(Path(video_path))
        base = 4.5 + lvl * 1.0
        has_audio = bool(probe.get("has_audio"))
        scores: dict[str, float | None] = {}
        for k in DIMENSIONS:
            if k in AUDIO_DIMENSIONS and not has_audio:
                scores[k] = None
            else:
                v = base + _jitter(Path(video_path), k)
                scores[k] = round(max(0.0, min(10.0, v)), 2)
        return ScoreResult(
            scores=scores,
            overall=_weighted(scores),
            rationale=f"mock judge: encoded level {lvl}",
            raw={"mock_level": lvl},
        )

    async def compare(
        self,
        video_a: Path,
        video_b: Path,
        prompt: str,
        probe_a: dict[str, Any] | None = None,
        probe_b: dict[str, Any] | None = None,
    ) -> PairwiseResult:
        la, lb = _level(Path(video_a)), _level(Path(video_b))
        if la > lb:
            winner = "A"
        elif lb > la:
            winner = "B"
        else:
            winner = "tie"
        return PairwiseResult(winner=winner, rationale=f"mock judge: levels {la} vs {lb}", raw={})
