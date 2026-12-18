"""Backward-compatible facade over the pipeline package.

New code should import from ``video_eval.pipeline`` directly.
"""

from __future__ import annotations

from .pipeline import (
    Prompt,
    _plan_pairs,
    adapter_fingerprint,
    build_report,
    load_prompts,
    load_score_records,
    load_votes,
    run_generation,
    run_pairwise,
    run_scoring,
    write_rank_report,
)

__all__ = [
    "Prompt",
    "_plan_pairs",
    "adapter_fingerprint",
    "build_report",
    "load_prompts",
    "load_score_records",
    "load_votes",
    "run_generation",
    "run_pairwise",
    "run_scoring",
    "write_rank_report",
]
