"""`validate` and `version` commands."""

from __future__ import annotations

import shutil
from pathlib import Path

import typer

from .. import __version__
from ..config import load_config
from ..pipeline import load_prompts
from .app import app, console


@app.command()
def validate(config: Path = typer.Option(..., "--config", "-c", help="YAML 配置文件路径")) -> None:
    """校验配置、提示词文件与运行环境（不调用任何 API）。"""
    cfg = load_config(config)
    prompts = load_prompts(cfg.prompts_path)
    use_cases = {p.use_case for p in prompts if p.use_case}
    capabilities = {p.capability for p in prompts if p.capability}
    console.print(f"配置 OK：{len(cfg.models)} 个模型，{len(prompts)} 条提示词")
    console.print(f"覆盖 {len(use_cases)} 个 use_case × {len(capabilities)} 个 capability")

    problems = 0
    real_models = [m for m in cfg.models if m.adapter != "mock"]
    if real_models and not shutil.which("ffmpeg"):
        console.print("[yellow]警告：未检测到 ffmpeg，真实视频将无法抽帧/探测（GIF 回退仍可用）[/yellow]")
    for m in cfg.models:
        if m.files:
            missing = [p for p in m.files.values() if not Path(p).exists()]
            if missing:
                console.print(f"[red]错误：模型 {m.name} 的 multipart 文件不存在：{missing}[/red]")
                problems += 1
    if cfg.judge.type == "vlm" and not cfg.judge.api_key:
        console.print("[red]错误：judge.type=vlm 但 api_key 为空[/red]")
        problems += 1
    if problems:
        raise typer.Exit(1)
    console.print("环境检查通过")


@app.command()
def version() -> None:
    console.print(f"video-eval-kit {__version__}")
