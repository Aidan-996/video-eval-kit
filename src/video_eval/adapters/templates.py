"""Small helpers shared by HTTP adapters: dotted-path digging, templating, base64."""

from __future__ import annotations

import base64
import binascii
from typing import Any

MISSING = object()


def dig(obj: Any, path: str | None) -> Any:
    """Resolve a dotted path like ``data.0.video_url`` inside nested JSON."""
    if path is None:
        return obj
    cur = obj
    for part in path.split("."):
        if part == "":
            continue
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return MISSING
        elif isinstance(cur, dict):
            if part not in cur:
                return MISSING
            cur = cur[part]
        else:
            return MISSING
    return cur


def render_template(value: Any, ctx: dict[str, str]) -> Any:
    """Recursively replace ``{{key}}`` placeholders in strings."""

    def sub(s: str) -> str:
        out = s
        for k, v in ctx.items():
            out = out.replace("{{" + k + "}}", v)
        return out

    if isinstance(value, str):
        return sub(value)
    if isinstance(value, list):
        return [render_template(v, ctx) for v in value]
    if isinstance(value, dict):
        return {sub(str(k)): render_template(v, ctx) for k, v in value.items()}
    return value


def decode_base64_video(value: str) -> bytes:
    """Decode raw base64 or a ``data:video/...;base64,`` payload."""
    payload = value.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        return base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as e:
        raise RuntimeError(f"invalid base64 video payload: {e}") from e
