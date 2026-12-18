"""CLI package: Typer app with commands split into small modules."""

from __future__ import annotations

from . import evaluate_cmds, generate_cmd, report_cmds, utils_cmds  # noqa: F401 - register commands
from .app import app

__all__ = ["app"]
