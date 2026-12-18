from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from video_eval.cache import Cache, make_key
from video_eval.config import ModelConfig, load_config
from video_eval.judges import frames as frames_mod
from video_eval.judges.frames import MediaToolMissingError
from video_eval.report import render_html, render_markdown
from video_eval.runner import run_generation, run_pairwise, run_scoring, write_rank_report

REPO = Path(__file__).resolve().parents[1]


def _write_cfg(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    cfg = f"""
models:
  - name: mock-alpha
    adapter: mock
  - name: mock-beta
    adapter: mock
  - name: mock-gamma
    adapter: mock
judge:
  type: mock
run:
  prompts_file: {REPO / 'prompts' / 'prompts.jsonl'}
  output_dir: {out}
  concurrency: 4
  n_boot: 40
  seed: 1
  duration: 10
  aspect_ratio: "16:9"
  pairwise_max_pairs_per_prompt: 10
"""
    p = tmp_path / "cfg.yaml"
    p.write_text(cfg, encoding="utf-8")
    return p


def test_full_pipeline_offline(tmp_path):
    cfg = load_config(_write_cfg(tmp_path))

    s = asyncio.run(run_generation(cfg, limit=3))
    assert s["generated"] == 9 and s["failed"] == 0

    # second run uses cache
    s2 = asyncio.run(run_generation(cfg, limit=3))
    assert s2["generated"] == 0 and s2["skipped"] == 9

    sc = asyncio.run(run_scoring(cfg, limit=3))
    assert sc["scored"] == 9 and sc["failed"] == 0

    bt = asyncio.run(run_pairwise(cfg, limit=3))
    assert bt["new_votes"] == 9 and bt["failed"] == 0
    assert bt["connected"] is True

    # rerun battle doesn't duplicate
    bt2 = asyncio.run(run_pairwise(cfg, limit=3))
    assert bt2["new_votes"] == 0 and bt2["existing"] == 9

    report_data = write_rank_report(cfg)
    out = cfg.output_path
    assert (out / "report.json").exists()
    assert (out / "leaderboard.md").exists()
    assert (out / "leaderboard.html").exists()

    assert [r["model"] for r in report_data["pairwise"]][0] in {"mock-alpha", "mock-beta", "mock-gamma"}
    assert all(r["overall"]["mean"] is not None for r in report_data["pointwise"])
    assert report_data["vote_count"] == 9
    assert report_data["score_count"] == 9
    assert "pairwise_by_use_case" in report_data and "pairwise_by_capability" in report_data
    assert all(p.get("avg_generation_s") is not None for p in report_data["probes"])

    md = render_markdown(report_data)
    html = render_html(report_data)
    assert "mock-gamma" in md and "mock-alpha" in md
    assert "盲测 Elo 按能力维度" in md
    assert "<table>" in html and "mock-beta" in html

    # report.json must be valid JSON
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["vote_count"] == 9


def test_scoring_preflight_fails_when_ffmpeg_missing(tmp_path, monkeypatch):
    cfg = load_config(_write_cfg(tmp_path))
    out = cfg.output_path
    mp4 = out / "videos" / "mock-alpha" / "p001.mp4"
    mp4.parent.mkdir(parents=True, exist_ok=True)
    mp4.write_bytes(b"fake")
    # pull real prompt text so the prompt_id matches
    prompts = {p.id: p for p in __import__("video_eval.runner", fromlist=["load_prompts"]).load_prompts(cfg.prompts_path)}
    rp = prompts["p001"]
    with Cache(out / "cache.sqlite") as cache:
        key = make_key("mock-alpha", rp.id, rp.prompt, {})
        cache.put(key, "mock-alpha", rp.id, rp.prompt, "ok", str(mp4), None, {})

    monkeypatch.setattr(frames_mod, "_FFMPEG", None)
    with pytest.raises(MediaToolMissingError):
        asyncio.run(run_scoring(cfg, limit=1))


def test_dry_run_and_max_calls_for_score_and_battle(tmp_path):
    cfg = load_config(_write_cfg(tmp_path))
    asyncio.run(run_generation(cfg, limit=2))
    cfg.judge.price_per_call = 0.1
    cfg.judge.repeats = 2

    s = asyncio.run(run_scoring(cfg, limit=2, dry_run=True, max_calls=2))
    assert s["planned"] == 6 and s["scored"] == 0 and s["skipped"] == 0
    assert s["judge_calls"] == 12
    assert s["cost_estimate"] == 1.2

    s2 = asyncio.run(run_scoring(cfg, limit=2, max_calls=2))
    assert s2["scored"] == 2 and s2["remaining"] == 4

    b = asyncio.run(run_pairwise(cfg, limit=2, dry_run=True))
    assert b["planned"] == 6 and b["new_votes"] == 0

    b2 = asyncio.run(run_pairwise(cfg, limit=2, max_calls=1))
    assert b2["new_votes"] == 1 and b2["remaining"] == 5


def test_plan_pairs_keeps_comparison_graph_connected():
    from video_eval.runner import Prompt, _plan_pairs
    from video_eval.stats.bradley_terry import is_connected

    prompts = [Prompt(id=f"p{i}", prompt="x") for i in range(3)]
    models = ["a", "b", "c", "d", "e"]
    gens = {(m, p.id): object() for m in models for p in prompts}
    pairs = _plan_pairs(prompts, models, gens, set(), [], max_pairs=2, seed=1)
    assert len(pairs) == 6
    votes = [{"model_a": a, "model_b": b, "winner": "A"} for _p, a, b, _s in pairs]
    assert is_connected(votes)
    # every chosen pair is canonical (sorted) and within quota
    per_prompt: dict[str, int] = {}
    for p, a, b, _s in pairs:
        assert a < b
        per_prompt[p.id] = per_prompt.get(p.id, 0) + 1
    assert all(v <= 2 for v in per_prompt.values())


def test_provider_concurrency_limit(tmp_path, monkeypatch):
    import video_eval.pipeline.generation as gen_mod
    from video_eval.adapters.mock import MockAdapter

    cfg = load_config(_write_cfg(tmp_path))
    cfg.models = [
        ModelConfig(name="m1", adapter="mock", provider="p"),
        ModelConfig(name="m2", adapter="mock", provider="p"),
        ModelConfig(name="m3", adapter="mock", provider="q"),
    ]
    cfg.run.provider_concurrency = {"p": 1}
    active = {"p": 0, "q": 0}
    peak = {"p": 0, "q": 0}

    class SlowAdapter(MockAdapter):
        async def generate(self, prompt, out_dir, stem, params):
            prov = self.cfg.provider or self.cfg.name
            active[prov] += 1
            peak[prov] = max(peak[prov], active[prov])
            await asyncio.sleep(0.05)
            try:
                return await super().generate(prompt, out_dir, stem, params)
            finally:
                active[prov] -= 1

    monkeypatch.setattr(
        gen_mod,
        "build_adapter",
        lambda m, client=None, timeout=60.0: SlowAdapter(m),
    )
    s = asyncio.run(run_generation(cfg, limit=2))
    assert s["generated"] == 6 and s["failed"] == 0
    assert peak["p"] == 1  # two models sharing provider p never exceed limit 1


def test_changing_judge_invalidates_cached_scores_and_votes(tmp_path):
    cfg = load_config(_write_cfg(tmp_path))
    asyncio.run(run_generation(cfg, limit=1))

    s1 = asyncio.run(run_scoring(cfg, limit=1))
    assert s1["scored"] == 3
    s2 = asyncio.run(run_scoring(cfg, limit=1))
    assert s2["skipped"] == 3 and s2["scored"] == 0

    cfg2 = load_config(_write_cfg(tmp_path))
    cfg2.judge.model = "mock-judge-v2"
    s3 = asyncio.run(run_scoring(cfg2, limit=1))
    assert s3["scored"] == 3 and s3["skipped"] == 0

    b1 = asyncio.run(run_pairwise(cfg, limit=1))
    assert b1["new_votes"] == 3
    b2 = asyncio.run(run_pairwise(cfg2, limit=1))
    assert b2["new_votes"] == 3  # old votes have a different fingerprint
