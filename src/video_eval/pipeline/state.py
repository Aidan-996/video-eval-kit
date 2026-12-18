"""Shared pipeline state: prompt dataclass, artifact paths, generation helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..cache import Generation
from ..config import Config
from .fingerprints import adapter_fingerprint


@dataclass
class Prompt:
    id: str
    prompt: str
    use_case: str = ""
    capability: str = ""


def load_prompts(path: Path) -> list[Prompt]:
    prompts: list[Prompt] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            obj = json.loads(line)
            prompts.append(
                Prompt(
                    id=str(obj["id"]),
                    prompt=str(obj["prompt"]),
                    use_case=str(obj.get("use_case", "")),
                    capability=str(obj.get("capability", "")),
                )
            )
    ids = [p.id for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prompt ids in prompts file")
    return prompts


def artifact_paths(cfg: Config) -> dict[str, Path]:
    out = cfg.output_path
    return {
        "out": out,
        "cache": out / "cache.sqlite",
        "videos": out / "videos",
        "scores": out / "scores",
        "votes": out / "votes.jsonl",
        "report_json": out / "report.json",
    }


def gen_params(cfg: Config, model_cfg: Any = None) -> dict[str, Any]:
    params: dict[str, Any] = {"duration": cfg.run.duration, "aspect_ratio": cfg.run.aspect_ratio}
    if model_cfg is not None:
        params["adapter"] = adapter_fingerprint(model_cfg)
    return params


def probe_of(gen: Generation) -> dict[str, Any]:
    p = gen.meta.get("probe") if isinstance(gen.meta, dict) else None
    return p if isinstance(p, dict) else {}


def require_video_path(gen: Generation) -> Path:
    if not gen.video_path:
        raise RuntimeError(f"generation {gen.model}/{gen.prompt_id} has no video_path")
    return Path(gen.video_path)
