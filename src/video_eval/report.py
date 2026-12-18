"""Render ranking reports as Markdown and standalone HTML."""

from __future__ import annotations

import html
import time
from typing import Any


def _fmt(v: Any, digits: int = 1) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _pairwise_table(rows: list[dict[str, Any]]) -> list[list[str]]:
    out = []
    for r in rows:
        out.append(
            [
                str(r["rank"]),
                r["model"],
                f"{r['score']:.1f} [{r['ci_low']:.1f}, {r['ci_high']:.1f}]",
                f"{r['rank_low']}–{r['rank_high']}",
                f"{r['wins']}/{r['losses']}/{r['ties']}",
            ]
        )
    return out


def _pointwise_table(rows: list[dict[str, Any]]) -> list[list[str]]:
    out = []
    for r in rows:
        o = r["overall"]
        dims = r["dimensions"]
        out.append(
            [
                str(r["rank"] if r["rank"] is not None else "—"),
                r["model"],
                f"{_fmt(o['mean'], 2)} [{_fmt(o['ci_low'], 2)}, {_fmt(o['ci_high'], 2)}]" if o["mean"] is not None else "—",
                str(r["n"]),
            ]
            + [_fmt(dims[d]["mean"], 2) for d in dims]
        )
    return out


def _probe_table(rows: list[dict[str, Any]]) -> list[list[str]]:
    out = []
    for r in rows:
        out.append(
            [
                r["model"],
                str(r["generated"]),
                str(r["failed"]),
                _fmt(r["avg_duration"], 2),
                _fmt(r["avg_width"], 0),
                _fmt(r["has_audio_ratio"], 2),
                _fmt(r["avg_black_ratio"], 3),
                _fmt(r["avg_freeze_ratio"], 3),
            ]
        )
    return out


def _group_tables(groups: dict[str, list[dict[str, Any]]]) -> list[tuple[str, list[list[str]]]]:
    out = []
    for name, rows in groups.items():
        table = []
        for r in rows:
            o = r["overall"]
            if o["mean"] is None:
                continue
            table.append(
                [
                    r["model"],
                    f"{o['mean']:.2f} [{o['ci_low']:.2f}, {o['ci_high']:.2f}]",
                    str(o["n"]),
                ]
            )
        out.append((name, table))
    return out


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_无数据_\n"
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return "\n".join(lines) + "\n"


def render_markdown(report: dict[str, Any]) -> str:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(report.get("generated_at", time.time())))
    parts: list[str] = []
    parts.append("# 视频模型测评排行榜\n")
    parts.append(f"_生成时间：{ts} ｜ 模型数：{len(report.get('models', []))} ｜ 评分记录：{report.get('score_count', 0)} ｜ 投票数：{report.get('vote_count', 0)}_\n")
    parts.append("## 一、两两盲测 Elo 排名（Bradley-Terry）\n")
    if report.get("pairwise"):
        if report.get("pairwise_connected") is False:
            parts.append("> ⚠️ 对比图不连通，部分模型之间没有直接或间接对局，排名解释需谨慎。\n")
        parts.append(
            _md_table(
                ["排名", "模型", "Elo [95% CI]", "排名区间", "胜/负/平"],
                _pairwise_table(report["pairwise"]),
            )
        )
    else:
        parts.append("_暂无盲测投票（先运行 `video-eval battle`）_\n")

    parts.append("\n## 二、自动评分排名（VLM 维度评分）\n")
    if report.get("pointwise") and any(r["overall"]["mean"] is not None for r in report["pointwise"]):
        dims = report.get("dimensions", {})
        headers = ["排名", "模型", "加权总分 [95% CI]", "样本"] + [f"{dims[d]['label']}" for d in dims]
        parts.append(_md_table(headers, _pointwise_table(report["pointwise"])))
        parts.append("\n> 分数为 0–10 分；CI 为 bootstrap 95% 置信区间；空音轨视频不参与音画相关维度均分。\n")
    else:
        parts.append("_暂无自动评分（先运行 `video-eval score`）_\n")

    parts.append("\n## 三、客观探针\n")
    parts.append(
        _md_table(
            ["模型", "成功", "失败", "平均时长(s)", "平均宽度(px)", "有音轨占比", "黑帧占比", "冻结帧占比"],
            _probe_table(report.get("probes", [])),
        )
    )

    for title, key in (("按使用场景", "pointwise_by_use_case"), ("按能力维度", "pointwise_by_capability")):
        groups = report.get(key) or {}
        if not groups:
            continue
        parts.append(f"\n## {title}（加权总分）\n")
        for name, table in _group_tables(groups):
            if not table:
                continue
            parts.append(f"### {name}\n")
            parts.append(_md_table(["模型", "加权总分 [95% CI]", "样本"], table))

    return "\n".join(parts)


def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "<p><em>无数据</em></p>"
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


def render_html(report: dict[str, Any]) -> str:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(report.get("generated_at", time.time())))
    css = """
    body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#1f2328}
    h1{font-size:1.6rem} h2{margin-top:2rem;border-bottom:1px solid #d0d7de;padding-bottom:.3rem}
    table{border-collapse:collapse;width:100%;margin:.5rem 0 1rem}
    th,td{border:1px solid #d0d7de;padding:.35rem .6rem;text-align:left;font-size:.9rem}
    th{background:#f6f8fa} tr:nth-child(even){background:#fafbfc}
    .meta{color:#57606a;font-size:.9rem} .note{color:#57606a;font-size:.85rem}
    """
    parts = [f"<h1>视频模型测评排行榜</h1><p class='meta'>生成时间：{html.escape(ts)} ｜ 模型数：{len(report.get('models', []))} ｜ 评分记录：{report.get('score_count', 0)} ｜ 投票数：{report.get('vote_count', 0)}</p>"]

    parts.append("<h2>一、两两盲测 Elo 排名（Bradley-Terry）</h2>")
    if report.get("pairwise"):
        if report.get("pairwise_connected") is False:
            parts.append("<p class='note'>⚠️ 对比图不连通，排名解释需谨慎。</p>")
        parts.append(_html_table(["排名", "模型", "Elo [95% CI]", "排名区间", "胜/负/平"], _pairwise_table(report["pairwise"])))
    else:
        parts.append("<p><em>暂无盲测投票</em></p>")

    parts.append("<h2>二、自动评分排名（VLM 维度评分）</h2>")
    if report.get("pointwise") and any(r["overall"]["mean"] is not None for r in report["pointwise"]):
        dims = report.get("dimensions", {})
        headers = ["排名", "模型", "加权总分 [95% CI]", "样本"] + [dims[d]["label"] for d in dims]
        parts.append(_html_table(headers, _pointwise_table(report["pointwise"])))
        parts.append("<p class='note'>分数为 0–10 分；CI 为 bootstrap 95% 置信区间。</p>")
    else:
        parts.append("<p><em>暂无自动评分</em></p>")

    parts.append("<h2>三、客观探针</h2>")
    parts.append(
        _html_table(
            ["模型", "成功", "失败", "平均时长(s)", "平均宽度(px)", "有音轨占比", "黑帧占比", "冻结帧占比"],
            _probe_table(report.get("probes", [])),
        )
    )

    for title, key in (("按使用场景", "pointwise_by_use_case"), ("按能力维度", "pointwise_by_capability")):
        groups = report.get(key) or {}
        if not groups:
            continue
        parts.append(f"<h2>{title}（加权总分）</h2>")
        for name, table in _group_tables(groups):
            if not table:
                continue
            parts.append(f"<h3>{html.escape(name)}</h3>")
            parts.append(_html_table(["模型", "加权总分 [95% CI]", "样本"], table))

    return f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>视频模型测评排行榜</title><style>{css}</style></head><body>{''.join(parts)}</body></html>"
