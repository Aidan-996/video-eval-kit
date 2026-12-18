"""Model adapters. Registry maps adapter name -> class."""

from __future__ import annotations

from .base import GenerationResult, ModelAdapter
from .http_generic import HttpGenericAdapter
from .mock import MockAdapter

ADAPTERS: dict[str, type[ModelAdapter]] = {
    "http_generic": HttpGenericAdapter,
    "mock": MockAdapter,
}


def build_adapter(cfg, client=None, timeout: float = 60.0) -> ModelAdapter:
    cls = ADAPTERS.get(cfg.adapter)
    if cls is None:
        raise ValueError(f"unknown adapter: {cfg.adapter}")
    if cls is HttpGenericAdapter:
        return cls(cfg, client=client, timeout=timeout)
    return cls(cfg)


__all__ = [
    "ADAPTERS",
    "GenerationResult",
    "ModelAdapter",
    "HttpGenericAdapter",
    "MockAdapter",
    "build_adapter",
]
