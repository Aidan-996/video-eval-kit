"""Judge registry: turns videos into scores or pairwise preferences."""

from __future__ import annotations

from .base import Judge, PairwiseResult, ScoreResult
from .mock import MockJudge
from .vlm_judge import VLMJudge

JUDGES: dict[str, type[Judge]] = {
    "mock": MockJudge,
    "vlm": VLMJudge,
}


def build_judge(cfg) -> Judge:
    cls = JUDGES.get(cfg.type)
    if cls is None:
        raise ValueError(f"unknown judge type: {cfg.type}")
    return cls(cfg)


__all__ = ["JUDGES", "Judge", "PairwiseResult", "ScoreResult", "MockJudge", "VLMJudge", "build_judge"]
