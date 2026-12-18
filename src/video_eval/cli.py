"""Command line interface: run -> score -> battle -> rank."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .config import load_config
from .report import render_html, render_markdown
from .runner import load_prompts, run_generation, run_pairwise, run_scoring, write_rank_report

app = typer.Typer(add_completion=False, help="AI 视频模型测评工具：批量生成、盲评打分、Elo 排名、报告输出。")
console = Console()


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
        console.print(
            f"待评分 {summary['planned']}（跳过 {summary['skipped']}），预估费用 ${summary['cost_estimate']}"
        )
        return
    console.print(
        f"评分完成：新增 {summary['scored']}，跳过 {summary['skipped']}，失败 {summary['failed']}"
        + (f"，剩余未评 {summary['remaining']}" if summary.get("remaining") else "")
    )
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
    summary = asyncio.run(
        run_pairwise(cfg, limit=limit, only_models=model, dry_run=dry_run, max_calls=max_calls)
    )
    if dry_run:
        console.print(
            f"待对比 {summary['planned']} 对（已有 {summary['existing']} 票），预估费用 ${summary['cost_estimate']}"
        )
        return
    console.print(
        f"盲测完成：新增票数 {summary['new_votes']}，已有 {summary['existing']}，失败 {summary['failed']}"
        + (f"，剩余未测 {summary['remaining']}" if summary.get("remaining") else "")
    )
    if summary.get("connected") is False:
        console.print("[yellow]注意：对比图不连通，部分模型之间缺少对比关系。[/yellow]")


@app.command()
def rank(config: Path = typer.Option(..., "--config", "-c")) -> None:
    """汇总评分与投票，拟合 Elo / 聚合分数，输出排行榜报告。"""
    cfg = load_config(config)
    report = write_rank_report(cfg)
    _print_summary(report)


@app.command()
def report(
    config: Path = typer.Option(..., "--config", "-c"),
    input: Path | None = typer.Option(None, "--input", help="已有 report.json 路径（默认读取输出目录）"),
) -> None:
    """根据已有 report.json 重新渲染 Markdown / HTML。"""
    cfg = load_config(config)
    rpath = input or (cfg.output_path / "report.json")
    report_data = json.loads(Path(rpath).read_text(encoding="utf-8"))
    (cfg.output_path / "leaderboard.md").write_text(render_markdown(report_data), encoding="utf-8")
    (cfg.output_path / "leaderboard.html").write_text(render_html(report_data), encoding="utf-8")
    console.print(f"已重新渲染：{cfg.output_path / 'leaderboard.md'} 与 leaderboard.html")


def _print_summary(report_data: dict) -> None:
    if report_data.get("pairwise"):
        t = Table(title="两两盲测 Elo 排名")
        for col in ("排名", "模型", "Elo", "95% CI", "排名区间", "胜负平"):
            t.add_column(col)
        for r in report_data["pairwise"]:
            t.add_row(
                str(r["rank"]),
                r["model"],
                f"{r['score']:.1f}",
                f"[{r['ci_low']:.1f}, {r['ci_high']:.1f}]",
                f"{r['rank_low']}–{r['rank_high']}",
                f"{r['wins']}/{r['losses']}/{r['ties']}",
            )
        console.print(t)
    else:
        console.print("[dim]暂无盲测数据[/dim]")
    if report_data.get("pointwise") and any(r["overall"]["mean"] is not None for r in report_data["pointwise"]):
        t = Table(title="自动评分排名")
        for col in ("排名", "模型", "加权总分", "95% CI", "样本"):
            t.add_column(col)
        for r in report_data["pointwise"]:
            o = r["overall"]
            if o["mean"] is None:
                continue
            t.add_row(str(r["rank"]), r["model"], f"{o['mean']:.2f}", f"[{o['ci_low']:.2f}, {o['ci_high']:.2f}]", str(r["n"]))
        console.print(t)
    else:
        console.print("[dim]暂无自动评分数据[/dim]")
    console.print("报告已写入输出目录：report.json / leaderboard.md / leaderboard.html")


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
