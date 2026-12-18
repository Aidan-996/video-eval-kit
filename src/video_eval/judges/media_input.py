"""Helpers to send real video clips (data URI) to video-capable judges."""

from __future__ import annotations

import base64
from pathlib import Path

MIME_BY_SUFFIX = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def video_to_data_uri(path: Path, max_mb: float = 20.0) -> str:
    p = Path(path)
    data = p.read_bytes()
    limit = int(max_mb * 1024 * 1024)
    if len(data) > limit:
        raise ValueError(f"视频 {p.name} 大小 {len(data) / 1048576:.1f}MB 超过 max_video_mb={max_mb}")
    mime = MIME_BY_SUFFIX.get(p.suffix.lower(), "application/octet-stream")
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
