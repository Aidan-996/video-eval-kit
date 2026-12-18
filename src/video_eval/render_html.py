"""Standalone HTML renderer for ranking reports."""

from __future__ import annotations

import html
import time
from typing import Any

from .render_md import PAIRWISE_HEADERS, PROBE_HEADERS
from .report_tables import (
    group_tables,
    pairwise_group_tables,
    pairwise_table,
    pointwise_table,
    probe_table,
    reliability_text,
    sig_table,
)

CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#1f2328}
h1{font-size:1.6rem} h2{margin-top:2rem;border-bottom:1px solid #d0d7de;padding-bottom:.3rem}
table{border-collapse:collapse;width:100%;margin:.5rem 0 1rem}
th,td{border:1px solid #d0d7de;padding:.35rem .6rem;text-align:left;font-size:.9rem}
th{background:#f6f8fa} tr:nth-child(even){background:#fafbfc}
.meta{color:#57606a;font-size:.9rem} .note{color:#57606a;font-size:.85rem}
"""


def html_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "<p><em>无数据</em></p>"
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


def render_html(report: dict[str, Any]) -> str:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(report.get("generated_at", time.time())))
    meta = (
        f"生成时间：{html.escape(ts)} ｜ 模型数：{len(report.get('models', []))} ｜ "
        f"评分记录：{report.get('score_count', 0)} ｜ 投票数：{report.get('vote_count', 0)}"
    )
    parts = [f"<h1>视频模型测评排行榜</h1><p class='meta'>{meta}</p>"]
    _html_pairwise(parts, report)
    _html_pointwise(parts, report)
    parts.append("<h2>三、客观探针</h2>")
    parts.append(html_table(PROBE_HEADERS, probe_table(report.get("probes", []))))
    _html_groups(parts, report)
    _html_pairwise_groups(parts, report)
    parts.append("<h2>四、显著性检验（bootstrap 配对差）</h2>")
    parts.append("<h3>两两盲测 Elo 差异</h3>")
    parts.append(
        html_table(
            ["模型 A", "模型 B", "ΔElo", "95% CI", "P(A>B)", "显著"],
            sig_table(report.get("pairwise_significance") or [], digits=1),
        )
    )
    parts.append("<h3>点式加权分差异</h3>")
    parts.append(
        html_table(
            ["模型 A", "模型 B", "Δ加权分", "95% CI", "P(A>B)", "显著"],
            sig_table(report.get("pointwise_significance") or [], digits=2),
        )
    )
    parts.append("<h2>五、裁判一致性</h2>")
    parts.append(f"<p class='note'>{html.escape(reliability_text(report.get('reliability') or {}))}</p>")
    body = "".join(parts)
    return f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>视频模型测评排行榜</title><style>{CSS}</style></head><body>{body}</body></html>"


def _html_pairwise(parts: list[str], report: dict[str, Any]) -> None:
    parts.append("<h2>一、两两盲测 Elo 排名（Bradley-Terry）</h2>")
    if not report.get("pairwise"):
        parts.append("<p><em>暂无盲测投票</em></p>")
        return
    if report.get("pairwise_connected") is False:
        parts.append("<p class='note'>⚠️ 对比图不连通，排名解释需谨慎。</p>")
    parts.append(html_table(PAIRWISE_HEADERS, pairwise_table(report["pairwise"])))


def _html_pointwise(parts: list[str], report: dict[str, Any]) -> None:
    parts.append("<h2>二、自动评分排名（VLM 维度评分）</h2>")
    rows = report.get("pointwise") or []
    if not any(r["overall"]["mean"] is not None for r in rows):
        parts.append("<p><em>暂无自动评分</em></p>")
        return
    dims = report.get("dimensions", {})
    headers = ["排名", "模型", "加权总分 [95% CI]", "样本"] + [dims[d]["label"] for d in dims]
    parts.append(html_table(headers, pointwise_table(rows)))
    parts.append("<p class='note'>分数为 0–10 分；CI 为 cluster bootstrap 95% 置信区间。</p>")


def _html_groups(parts: list[str], report: dict[str, Any]) -> None:
    for title, key in (("按使用场景", "pointwise_by_use_case"), ("按能力维度", "pointwise_by_capability")):
        groups = report.get(key) or {}
        if not groups:
            continue
        parts.append(f"<h2>{title}（加权总分）</h2>")
        for name, table in group_tables(groups):
            if table:
                parts.append(f"<h3>{html.escape(name)}</h3>")
                parts.append(html_table(["模型", "加权总分 [95% CI]", "样本"], table))


def _html_pairwise_groups(parts: list[str], report: dict[str, Any]) -> None:
    for title, key in (("盲测 Elo 按使用场景", "pairwise_by_use_case"), ("盲测 Elo 按能力维度", "pairwise_by_capability")):
        groups = report.get(key) or {}
        if not groups:
            continue
        parts.append(f"<h2>{title}</h2>")
        for name, table in pairwise_group_tables(groups):
            parts.append(f"<h3>{html.escape(name)}</h3>")
            parts.append(html_table(PAIRWISE_HEADERS, table))
