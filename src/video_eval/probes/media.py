"""Objective media probes: technical metadata and simple quality flags.

Uses ffprobe/ffmpeg when available. Falls back to Pillow for GIF/WebP/PNG
sequences so the offline mock pipeline still produces probe data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageSequence

from .ffmpeg import FFMPEG, ffmpeg_stats, probe_ffprobe


def probe_pillow(path: Path) -> dict[str, Any] | None:
    try:
        with Image.open(path) as im:
            n_frames = getattr(im, "n_frames", 1)
            width, height = im.size
            duration_ms = im.info.get("duration")
            duration = round(n_frames * float(duration_ms) / 1000.0, 3) if duration_ms else None
            return {
                "width": width,
                "height": height,
                "duration": duration,
                "fps": round(1000.0 / float(duration_ms), 3) if duration_ms else None,
                "has_audio": False,
                "n_frames": n_frames,
                "probe_backend": "pillow",
            }
    except Exception:
        return None


def _frame_stats(frames: list[Image.Image]) -> dict[str, float]:
    """Approximate black-frame and freeze ratios from sampled frames."""
    if not frames:
        return {"black_ratio": 0.0, "freeze_ratio": 0.0}
    pixels = [f.resize((32, 18)).tobytes() for f in frames]
    means = [sum(px) / len(px) for px in pixels]
    black = sum(1 for m in means if m < 8.0) / len(means)
    frozen = 0
    for a, b in zip(pixels, pixels[1:], strict=False):
        diff = sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)
        if diff < 0.5:
            frozen += 1
    freeze_ratio = frozen / max(1, len(pixels) - 1)
    return {"black_ratio": round(black, 3), "freeze_ratio": round(freeze_ratio, 3)}


def _sampled_pil_frames(path: Path, max_frames: int = 16) -> list[Image.Image]:
    try:
        with Image.open(path) as im:
            n = getattr(im, "n_frames", 1)
            if n <= max_frames:
                return [f.convert("RGB").copy() for f in ImageSequence.Iterator(im)]
            step = n / max_frames
            idxs = {int(i * step) for i in range(max_frames)}
            out = []
            for i, f in enumerate(ImageSequence.Iterator(im)):
                if i in idxs:
                    out.append(f.convert("RGB").copy())
            return out
    except Exception:
        return []


def probe(path: str | Path) -> dict[str, Any]:
    """Return technical metadata and quality flags for a video file."""
    p = Path(path)
    res: dict[str, Any] = {
        "exists": p.exists(),
        "size_bytes": p.stat().st_size if p.exists() else 0,
        "width": None,
        "height": None,
        "duration": None,
        "fps": None,
        "has_audio": False,
        "black_ratio": 0.0,
        "freeze_ratio": 0.0,
        "probe_backend": "none",
        "ok": False,
    }
    if not p.exists() or p.stat().st_size == 0:
        return res

    info = probe_ffprobe(p) or probe_pillow(p)
    if info is None:
        return res
    n_frames = info.pop("n_frames", None)
    res.update(info)
    if n_frames is not None:
        res["n_frames"] = n_frames

    if info["probe_backend"] == "pillow":
        res.update(_frame_stats(_sampled_pil_frames(p)))
    elif FFMPEG:
        res.update(ffmpeg_stats(p))

    res["ok"] = bool(res["width"] and res["height"] and (res["duration"] or 0) > 0)
    return res
