"""`run` command: batch generation."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.table import Table

from ..config import load_config
from ..pipeline import run_generation
from .app import app, console


@app.command()
def run(
    config: Path = typer.Option(..., "--config", "-c", help="YAML 配置文件路径"),
    limit: int | None = typer.Option(None, "--limit", help="只跑前 N 条提示词"),
    model: list[str] | None = typer.Option(None, "--model", "-m", help="只跑指定模型（可重复）"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只统计待生成数量与预估费用"),
) -> None:
    """批量调用视频模型生成视频（带缓存、断点续跑）。"""
    cfg = load_config(config)
    summary = asyncio.run(run_generation(cfg, limit=limit, dry_run=dry_run, only_models=model))
    table = Table(title="生成任务汇总" + ("（dry-run）" if dry_run else ""))
    for k in ("planned", "generated", "skipped", "failed", "cost_estimate"):
        table.add_row(k, str(summary.get(k)))
    console.print(table)
    if summary["errors"]:
        console.print(f"[red]{len(summary['errors'])} 个错误[/red]；示例：{summary['errors'][0]}")
    if dry_run:
        console.print(f"预估费用：${summary['cost_estimate']}（基于各模型 price_per_minute）")
