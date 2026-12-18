"""Adapter interface for video generation models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GenerationResult:
    video_path: Path
    meta: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] | None = None


class ModelAdapter(ABC):
    """Each adapter turns a prompt into a local video file."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg

    @abstractmethod
    async def generate(self, prompt: str, out_dir: Path, stem: str, params: dict[str, Any]) -> GenerationResult:
        """Generate one video and return the local path."""

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        return None
