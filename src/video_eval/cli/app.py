"""Shared Typer app and console instance."""

from __future__ import annotations

import typer
from rich.console import Console

app = typer.Typer(add_completion=False, help="AI 视频模型测评工具：批量生成、盲评打分、Elo 排名、报告输出。")
console = Console()
