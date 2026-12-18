from __future__ import annotations

import json
from pathlib import Path

from video_eval.judges.scheme import DIMENSIONS

REPO = Path(__file__).resolve().parents[1]


def test_prompt_set_is_balanced_and_valid():
    path = REPO / "prompts" / "prompts.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 100
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids)
    for r in rows:
        assert isinstance(r["prompt"], str) and len(r["prompt"]) > 10
        assert r.get("use_case") and r.get("capability")

    pairs = {(r["use_case"], r["capability"]) for r in rows}
    assert len(pairs) == len(rows), "each use_case x capability pair should appear once"

    # capability labels should cover the scoring dimensions' taxonomy where applicable
    caps = {r["capability"] for r in rows}
    assert {"Physics", "Human Anatomy", "Camera Control", "Text Rendering"} <= caps
    assert len(DIMENSIONS) == 10
