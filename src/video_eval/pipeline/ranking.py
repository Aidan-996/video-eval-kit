"""Aggregate scores/votes into reports and write leaderboard artifacts."""

from __future__ import annotations

import json
import time
from typing import Any

from ..config import Config
from ..judges.scheme import DIMENSIONS
from ..stats.aggregate import aggregate_by_group, aggregate_scores
from ..stats.bradley_terry import fit_elo, is_connected
from ..stats.reliability import build_reliability
from ..stats.significance import pairwise_significance, pointwise_significance
from .battles import _current_votes
from .fingerprints import score_fingerprint
from .probes_summary import probe_summary
from .state import artifact_paths


def load_score_records(cfg: Config) -> list[dict[str, Any]]:
    paths = artifact_paths(cfg)
    records: list[dict[str, Any]] = []
    if not paths["scores"].exists():
        return records
    for f in sorted(paths["scores"].rglob("*.json")):
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if rec.get("fingerprint") != score_fingerprint(rec.get("prompt", ""), cfg):
            continue
        records.append(rec)
    return records


def _pairwise_groups(cfg: Config, votes: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for v in votes:
        g = v.get(key)
        if g:
            groups.setdefault(str(g), []).append(v)
    out: dict[str, list[dict[str, Any]]] = {}
    for g, gvotes in sorted(groups.items()):
        rows = fit_elo(gvotes, anchor=cfg.run.elo_anchor, n_boot=cfg.run.n_boot, seed=cfg.run.seed)
        if rows:
            out[g] = rows
    return out


def build_report(cfg: Config) -> dict[str, Any]:
    paths = artifact_paths(cfg)
    model_names = [m.name for m in cfg.models]

    score_records = load_score_records(cfg)
    pointwise = aggregate_scores(score_records, models=model_names, n_boot=cfg.run.n_boot, seed=cfg.run.seed)
    by_use_case = aggregate_by_group(score_records, "use_case", n_boot=cfg.run.n_boot, seed=cfg.run.seed)
    by_capability = aggregate_by_group(score_records, "capability", n_boot=cfg.run.n_boot, seed=cfg.run.seed)

    votes = _current_votes(cfg, paths)
    pairwise = fit_elo(votes, anchor=cfg.run.elo_anchor, n_boot=cfg.run.n_boot, seed=cfg.run.seed)

    return {
        "generated_at": time.time(),
        "models": model_names,
        "dimensions": {k: {"label": v[0], "weight": v[2]} for k, v in DIMENSIONS.items()},
        "probes": probe_summary(cfg, paths),
        "pointwise": pointwise,
        "pointwise_by_use_case": by_use_case,
        "pointwise_by_capability": by_capability,
        "pairwise": pairwise,
        "pairwise_by_use_case": _pairwise_groups(cfg, votes, "use_case"),
        "pairwise_by_capability": _pairwise_groups(cfg, votes, "capability"),
        "pairwise_significance": pairwise_significance(
            votes, anchor=cfg.run.elo_anchor, n_boot=cfg.run.n_boot, seed=cfg.run.seed
        ),
        "pointwise_significance": pointwise_significance(
            score_records, models=model_names, n_boot=cfg.run.n_boot, seed=cfg.run.seed
        ),
        "reliability": build_reliability(score_records, votes),
        "pairwise_connected": is_connected(votes) if votes else None,
        "vote_count": len(votes),
        "score_count": len(score_records),
    }


def write_rank_report(cfg: Config) -> dict[str, Any]:
    from ..report import render_html, render_markdown

    paths = artifact_paths(cfg)
    paths["out"].mkdir(parents=True, exist_ok=True)
    report = build_report(cfg)
    paths["report_json"].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (paths["out"] / "leaderboard.md").write_text(render_markdown(report), encoding="utf-8")
    (paths["out"] / "leaderboard.html").write_text(render_html(report), encoding="utf-8")
    return report
