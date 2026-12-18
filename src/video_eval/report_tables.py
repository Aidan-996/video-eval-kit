"""Convert report data into table rows shared by Markdown/HTML renderers."""

from __future__ import annotations

from typing import Any


def fmt(v: Any, digits: int = 1) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def pairwise_table(rows: list[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            str(r["rank"]),
            r["model"],
            f"{r['score']:.1f} [{r['ci_low']:.1f}, {r['ci_high']:.1f}]",
            f"{r['rank_low']}–{r['rank_high']}",
            f"{r['wins']}/{r['losses']}/{r['ties']}",
        ]
        for r in rows
    ]


def pointwise_table(rows: list[dict[str, Any]]) -> list[list[str]]:
    out = []
    for r in rows:
        o = r["overall"]
        dims = r["dimensions"]
        overall = (
            f"{fmt(o['mean'], 2)} [{fmt(o['ci_low'], 2)}, {fmt(o['ci_high'], 2)}]"
            if o["mean"] is not None
            else "—"
        )
        out.append(
            [str(r["rank"] if r["rank"] is not None else "—"), r["model"], overall, str(r["n"])]
            + [fmt(dims[d]["mean"], 2) for d in dims]
        )
    return out


def probe_table(rows: list[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            r["model"],
            str(r["generated"]),
            str(r["failed"]),
            fmt(r["avg_duration"], 2),
            fmt(r["avg_width"], 0),
            fmt(r["has_audio_ratio"], 2),
            fmt(r["avg_black_ratio"], 3),
            fmt(r["avg_freeze_ratio"], 3),
            fmt(r.get("avg_generation_s"), 2),
        ]
        for r in rows
    ]


def group_tables(groups: dict[str, list[dict[str, Any]]]) -> list[tuple[str, list[list[str]]]]:
    out = []
    for name, rows in groups.items():
        table = []
        for r in rows:
            o = r["overall"]
            if o["mean"] is None:
                continue
            table.append([r["model"], f"{o['mean']:.2f} [{o['ci_low']:.2f}, {o['ci_high']:.2f}]", str(o["n"])])
        out.append((name, table))
    return out


def pairwise_group_tables(groups: dict[str, list[dict[str, Any]]]) -> list[tuple[str, list[list[str]]]]:
    return [(name, pairwise_table(rows)) for name, rows in groups.items() if rows]


def sig_table(rows: list[dict[str, Any]], digits: int = 1) -> list[list[str]]:
    return [
        [
            r["model_a"],
            r["model_b"],
            fmt(r["diff"], digits),
            f"[{fmt(r['ci_low'], digits)}, {fmt(r['ci_high'], digits)}]",
            fmt(r["p_a_better"], 3),
            "是" if r["significant"] else "否",
        ]
        for r in rows
    ]


def reliability_text(rel: dict[str, Any]) -> str:
    pw = rel.get("pointwise", {})
    bt = rel.get("pairwise", {})
    return (
        f"点式重复样本：{pw.get('videos_with_repeats', 0)} 条，平均总分标准差 "
        f"{fmt(pw.get('avg_overall_std'), 3)}；两两重复样本：{bt.get('votes_with_repeats', 0)} 票，"
        f"平均多数一致率 {fmt(bt.get('avg_majority_agreement'), 3)}"
    )
