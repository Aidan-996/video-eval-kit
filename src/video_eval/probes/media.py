"""Objective media probes: technical metadata and simple quality flags.

Uses ffprobe/ffmpeg when available. Falls back to Pillow for GIF/WebP/PNG
sequences so the offline mock pipeline still produces probe data.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageSequence

_FFPROBE = shutil.which("ffprobe")
_FFMPEG = shutil.which("ffmpeg")


def _probe_ffprobe(path: Path) -> dict[str, Any] | None:
    if not _FFPROBE:
        return None
    try:
        out = subprocess.run(
            [
                _FFPROBE,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            timeout=30,
            check=False,
        )
        if out.returncode != 0:
            return None
        data = json.loads(out.stdout.decode("utf-8", errors="replace"))
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None

    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v is None:
        return None
    fps = None
    rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or ""
    if "/" in rate:
        num, _, den = rate.partition("/")
        try:
            fps = round(float(num) / float(den), 3) if float(den) else None
        except ValueError:
            fps = None
    duration = None
    try:
        duration = float(data.get("format", {}).get("duration") or v.get("duration") or 0) or None
    except (TypeError, ValueError):
        duration = None
    return {
        "width": v.get("width"),
        "height": v.get("height"),
        "duration": duration,
        "fps": fps,
        "has_audio": a is not None,
        "probe_backend": "ffprobe",
    }


def _probe_pillow(path: Path) -> dict[str, Any] | None:
    try:
        with Image.open(path) as im:
            n_frames = getattr(im, "n_frames", 1)
            width, height = im.size
            duration_ms = im.info.get("duration")
            duration = None
            if duration_ms:
                duration = round(n_frames * float(duration_ms) / 1000.0, 3)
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
    small = [f.resize((32, 18)) for f in frames]
    pixels = [s.tobytes() for s in small]  # RGB bytes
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

    info = _probe_ffprobe(p)
    if info is None:
        info = _probe_pillow(p)
    if info is None:
        return res
    res.update({k: v for k, v in info.items() if k != "n_frames"})
    if "n_frames" in info:
        res["n_frames"] = info["n_frames"]

    if info["probe_backend"] == "pillow":
        frames = _sampled_pil_frames(p)
        res.update(_frame_stats(frames))
    elif _FFMPEG:
        res.update(_ffmpeg_stats(p))

    res["ok"] = bool(res["width"] and res["height"] and (res["duration"] or 0) > 0)
    return res


def _ffmpeg_stats(path: Path) -> dict[str, float]:
    """Use ffmpeg's blackdetect/freezedetect for rough ratios."""
    out: dict[str, float] = {"black_ratio": 0.0, "freeze_ratio": 0.0}
    ffmpeg = _FFMPEG
    if not ffmpeg:
        return out
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-i",
                str(path),
                "-vf",
                "blackdetect=d=0.1:pix_th=0.1,freezedetect=n=-60dB:d=0.3",
                "-an",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
        text = proc.stderr.decode("utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return out
    duration = 0.0
    for line in text.splitlines():
        if "Duration:" in line:
            try:
                ts = line.split("Duration:")[1].split(",")[0].strip()
                h, m, s = ts.split(":")
                duration = int(h) * 3600 + int(m) * 60 + float(s)
            except (ValueError, IndexError):
                pass
    if duration <= 0:
        return out
    black = 0.0
    freeze = 0.0
    for line in text.splitlines():
        if "black_duration:" in line:
            try:
                black += float(line.split("black_duration:")[1].split()[0])
            except (ValueError, IndexError):
                pass
        if "freeze_duration:" in line:
            try:
                freeze += float(line.split("freeze_duration:")[1].split()[0])
            except (ValueError, IndexError):
                pass
    out["black_ratio"] = round(min(1.0, black / duration), 3)
    out["freeze_ratio"] = round(min(1.0, freeze / duration), 3)
    return out
