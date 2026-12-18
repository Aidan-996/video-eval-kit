"""Judge interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ScoreResult:
    scores: dict[str, float | None]
    overall: float | None
    rationale: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    repeat_scores: list[dict[str, float | None]] = field(default_factory=list)


@dataclass
class PairwiseResult:
    winner: str  # "A" | "B" | "tie"
    rationale: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class Judge(ABC):
    def __init__(self, cfg) -> None:
        self.cfg = cfg

    @abstractmethod
    async def score(self, video_path: Path, prompt: str, probe: dict[str, Any]) -> ScoreResult:
        """Pointwise rubric scoring of one video."""

    @abstractmethod
    async def compare(
        self,
        video_a: Path,
        video_b: Path,
        prompt: str,
        probe_a: dict[str, Any] | None = None,
        probe_b: dict[str, Any] | None = None,
    ) -> PairwiseResult:
        """Blind pairwise comparison: which video is better, A, B or tie?"""

    async def aclose(self) -> None:  # pragma: no cover
        return None
