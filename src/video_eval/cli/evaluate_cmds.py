"""`score` and `battle` commands: pointwise judging and pairwise votes."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer

from ..config import load_config
from ..pipeline import run_pairwise, run_scoring
from .app import app, console


@app.command()
def score(
    config: Path = typer.Option(..., "--config", "-c"),
    limit: int | None = typer.Option(None, "--limit", help="只评前 N 条提示词"),
    model: list[str] | None = typer.Option(None, "--model", "-m", help="只评指定模型"),
    force: bool = typer.Option(False, "--force", help="覆盖已有评分"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只统计待评分数量与预估费用"),
    max_calls: int | None = typer.Option(None, "--max-calls", help="本次最多调用裁判 N 次（覆盖配置）"),
) -> None:
    """对已生成的视频做点式维度评分（VLM 裁判）。"""
    cfg = load_config(config)
    summary = asyncio.run(
        run_scoring(cfg, limit=limit, only_models=model, force=force, dry_run=dry_run, max_calls=max_calls)
    )
    if dry_run:
        console.print(f"待评分 {summary['planned']}（跳过 {summary['skipped']}），预估费用 ${summary['cost_estimate']}")
        return
    msg = f"评分完成：新增 {summary['scored']}，跳过 {summary['skipped']}，失败 {summary['failed']}"
    if summary.get("remaining"):
        msg += f"，剩余未评 {summary['remaining']}"
    console.print(msg)
    for e in summary["errors"][:3]:
        console.print(f"[red]{e}[/red]")


@app.command()
def battle(
    config: Path = typer.Option(..., "--config", "-c"),
    limit: int | None = typer.Option(None, "--limit", help="只对前 N 条提示词做盲测"),
    model: list[str] | None = typer.Option(None, "--model", "-m", help="只让指定模型参赛"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只统计待对比对数与预估费用"),
    max_calls: int | None = typer.Option(None, "--max-calls", help="本次最多调用裁判 N 次（覆盖配置）"),
) -> None:
    """对同一提示词下的模型做两两盲测对比，记录投票。"""
    cfg = load_config(config)
    summary = asyncio.run(run_pairwise(cfg, limit=limit, only_models=model, dry_run=dry_run, max_calls=max_calls))
    if dry_run:
        console.print(f"待对比 {summary['planned']} 对（已有 {summary['existing']} 票），预估费用 ${summary['cost_estimate']}")
        return
    msg = f"盲测完成：新增票数 {summary['new_votes']}，已有 {summary['existing']}，失败 {summary['failed']}"
    if summary.get("remaining"):
        msg += f"，剩余未测 {summary['remaining']}"
    console.print(msg)
    if summary.get("connected") is False:
        console.print("[yellow]注意：对比图不连通，部分模型之间缺少对比关系。[/yellow]")
