"""Markdown renderer for ranking reports."""

from __future__ import annotations

import time
from typing import Any

from .report_tables import (
    group_tables,
    pairwise_group_tables,
    pairwise_table,
    pointwise_table,
    probe_table,
    reliability_text,
    sig_table,
)

PAIRWISE_HEADERS = ["排名", "模型", "Elo [95% CI]", "排名区间", "胜/负/平"]
PROBE_HEADERS = ["模型", "成功", "失败", "平均时长(s)", "平均宽度(px)", "有音轨占比", "黑帧占比", "冻结帧占比", "平均生成耗时(s)"]


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_无数据_\n"
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return "\n".join(lines) + "\n"


def render_markdown(report: dict[str, Any]) -> str:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(report.get("generated_at", time.time())))
    parts = [
        "# 视频模型测评排行榜\n",
        f"_生成时间：{ts} ｜ 模型数：{len(report.get('models', []))} ｜ "
        f"评分记录：{report.get('score_count', 0)} ｜ 投票数：{report.get('vote_count', 0)}_\n",
        "## 一、两两盲测 Elo 排名（Bradley-Terry）\n",
    ]
    _md_pairwise(parts, report)
    parts.append("\n## 二、自动评分排名（VLM 维度评分）\n")
    _md_pointwise(parts, report)
    parts.append("\n## 三、客观探针\n")
    parts.append(md_table(PROBE_HEADERS, probe_table(report.get("probes", []))))
    _md_groups(parts, report)
    _md_pairwise_groups(parts, report)
    _md_significance(parts, report)
    parts.append("\n## 五、裁判一致性\n")
    parts.append(reliability_text(report.get("reliability") or {}) + "\n")
    return "\n".join(parts)


def _md_significance(parts: list[str], report: dict[str, Any]) -> None:
    parts.append("\n## 四、显著性检验（bootstrap 配对差）\n")
    parts.append("### 两两盲测 Elo 差异\n")
    parts.append(
        md_table(
            ["模型 A", "模型 B", "ΔElo", "95% CI", "P(A>B)", "显著"],
            sig_table(report.get("pairwise_significance") or [], digits=1),
        )
    )
    parts.append("### 点式加权分差异\n")
    parts.append(
        md_table(
            ["模型 A", "模型 B", "Δ加权分", "95% CI", "P(A>B)", "显著"],
            sig_table(report.get("pointwise_significance") or [], digits=2),
        )
    )


def _md_pairwise(parts: list[str], report: dict[str, Any]) -> None:
    if not report.get("pairwise"):
        parts.append("_暂无盲测投票（先运行 `video-eval battle`）_\n")
        return
    if report.get("pairwise_connected") is False:
        parts.append("> ⚠️ 对比图不连通，部分模型之间没有直接或间接对局，排名解释需谨慎。\n")
    parts.append(md_table(PAIRWISE_HEADERS, pairwise_table(report["pairwise"])))


def _md_pointwise(parts: list[str], report: dict[str, Any]) -> None:
    rows = report.get("pointwise") or []
    if not any(r["overall"]["mean"] is not None for r in rows):
        parts.append("_暂无自动评分（先运行 `video-eval score`）_\n")
        return
    dims = report.get("dimensions", {})
    headers = ["排名", "模型", "加权总分 [95% CI]", "样本"] + [dims[d]["label"] for d in dims]
    parts.append(md_table(headers, pointwise_table(rows)))
    parts.append("\n> 分数为 0–10 分；CI 为 cluster bootstrap 95% 置信区间。\n")


def _md_groups(parts: list[str], report: dict[str, Any]) -> None:
    for title, key in (("按使用场景", "pointwise_by_use_case"), ("按能力维度", "pointwise_by_capability")):
        groups = report.get(key) or {}
        if not groups:
            continue
        parts.append(f"\n## {title}（加权总分）\n")
        for name, table in group_tables(groups):
            if table:
                parts.append(f"### {name}\n")
                parts.append(md_table(["模型", "加权总分 [95% CI]", "样本"], table))


def _md_pairwise_groups(parts: list[str], report: dict[str, Any]) -> None:
    for title, key in (("盲测 Elo 按使用场景", "pairwise_by_use_case"), ("盲测 Elo 按能力维度", "pairwise_by_capability")):
        groups = report.get(key) or {}
        if not groups:
            continue
        parts.append(f"\n## {title}\n")
        for name, table in pairwise_group_tables(groups):
            parts.append(f"### {name}\n")
            parts.append(md_table(PAIRWISE_HEADERS, table))
