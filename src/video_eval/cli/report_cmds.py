"""`rank` and `report` commands: ranking and rendering."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.table import Table

from ..config import load_config
from ..pipeline import write_rank_report
from ..report import render_html, render_markdown
from .app import app, console


@app.command()
def rank(config: Path = typer.Option(..., "--config", "-c")) -> None:
    """汇总评分与投票，拟合 Elo / 聚合分数，输出排行榜报告。"""
    cfg = load_config(config)
    report_data = write_rank_report(cfg)
    _print_summary(report_data)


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
    _print_elo(report_data)
    _print_pointwise(report_data)
    console.print("报告已写入输出目录：report.json / leaderboard.md / leaderboard.html")


def _print_elo(report_data: dict) -> None:
    if not report_data.get("pairwise"):
        console.print("[dim]暂无盲测数据[/dim]")
        return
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


def _print_pointwise(report_data: dict) -> None:
    rows = [r for r in report_data.get("pointwise", []) if r["overall"]["mean"] is not None]
    if not rows:
        console.print("[dim]暂无自动评分数据[/dim]")
        return
    t = Table(title="自动评分排名")
    for col in ("排名", "模型", "加权总分", "95% CI", "样本"):
        t.add_column(col)
    for r in rows:
        o = r["overall"]
        t.add_row(
            str(r["rank"]),
            r["model"],
            f"{o['mean']:.2f}",
            f"[{o['ci_low']:.2f}, {o['ci_high']:.2f}]",
            str(r["n"]),
        )
    console.print(t)
