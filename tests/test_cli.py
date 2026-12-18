from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from video_eval.cli import app

REPO = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _write_cfg(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    cfg = f"""
models:
  - name: mock-alpha
    adapter: mock
  - name: mock-beta
    adapter: mock
judge:
  type: mock
run:
  prompts_file: {REPO / 'prompts' / 'prompts.jsonl'}
  output_dir: {out}
  concurrency: 2
  n_boot: 20
  seed: 1
  duration: 10
  aspect_ratio: "16:9"
  pairwise_max_pairs_per_prompt: 5
"""
    p = tmp_path / "cfg.yaml"
    p.write_text(cfg, encoding="utf-8")
    return p


def test_version_command():
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    assert "video-eval-kit" in res.output


def test_validate_command(tmp_path):
    cfg = _write_cfg(tmp_path)
    res = runner.invoke(app, ["validate", "-c", str(cfg)])
    assert res.exit_code == 0
    assert "环境检查通过" in res.output


def test_cli_mock_pipeline(tmp_path):
    cfg = _write_cfg(tmp_path)

    res = runner.invoke(app, ["run", "-c", str(cfg), "--limit", "1", "--dry-run"])
    assert res.exit_code == 0
    assert "planned" in res.output

    res = runner.invoke(app, ["run", "-c", str(cfg), "--limit", "1"])
    assert res.exit_code == 0

    res = runner.invoke(app, ["score", "-c", str(cfg), "--limit", "1", "--dry-run"])
    assert res.exit_code == 0
    assert "待评分" in res.output

    res = runner.invoke(app, ["score", "-c", str(cfg), "--limit", "1"])
    assert res.exit_code == 0

    res = runner.invoke(app, ["battle", "-c", str(cfg), "--limit", "1", "--dry-run"])
    assert res.exit_code == 0
    assert "待对比" in res.output

    res = runner.invoke(app, ["battle", "-c", str(cfg), "--limit", "1"])
    assert res.exit_code == 0

    res = runner.invoke(app, ["rank", "-c", str(cfg)])
    assert res.exit_code == 0
    out = tmp_path / "out"
    assert (out / "report.json").exists()
    assert (out / "leaderboard.md").exists()
    assert (out / "leaderboard.html").exists()
