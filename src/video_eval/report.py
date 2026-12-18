"""Report rendering facade: Markdown and standalone HTML."""

from __future__ import annotations

from .render_html import render_html
from .render_md import render_markdown

__all__ = ["render_html", "render_markdown"]
