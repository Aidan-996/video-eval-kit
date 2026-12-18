"""ffprobe/ffmpeg-based media probes."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

FFPROBE = shutil.which("ffprobe")
FFMPEG = shutil.which("ffmpeg")


def probe_ffprobe(path: Path) -> dict[str, Any] | None:
    if not FFPROBE:
        return None
    cmd = [FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
        if out.returncode != 0:
            return None
        data = json.loads(out.stdout.decode("utf-8", errors="replace"))
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    return _parse_ffprobe_json(data)


def _parse_ffprobe_json(data: dict[str, Any]) -> dict[str, Any] | None:
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v is None:
        return None
    return {
        "width": v.get("width"),
        "height": v.get("height"),
        "duration": _duration(data, v),
        "fps": _fps(v),
        "has_audio": a is not None,
        "probe_backend": "ffprobe",
    }


def _fps(video: dict[str, Any]) -> float | None:
    rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or ""
    if "/" not in rate:
        return None
    num, _, den = rate.partition("/")
    try:
        return round(float(num) / float(den), 3) if float(den) else None
    except ValueError:
        return None


def _duration(data: dict[str, Any], video: dict[str, Any]) -> float | None:
    try:
        return float(data.get("format", {}).get("duration") or video.get("duration") or 0) or None
    except (TypeError, ValueError):
        return None


def ffmpeg_stats(path: Path) -> dict[str, float]:
    """Use ffmpeg's blackdetect/freezedetect for rough ratios."""
    out: dict[str, float] = {"black_ratio": 0.0, "freeze_ratio": 0.0}
    if not FFMPEG:
        return out
    cmd = [
        FFMPEG, "-hide_banner", "-i", str(path),
        "-vf", "blackdetect=d=0.1:pix_th=0.1,freezedetect=n=-60dB:d=0.3",
        "-an", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
        text = proc.stderr.decode("utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return out
    duration = _parse_duration_text(text)
    if duration <= 0:
        return out
    black = _sum_metric(text, "black_duration:")
    freeze = _sum_metric(text, "freeze_duration:")
    out["black_ratio"] = round(min(1.0, black / duration), 3)
    out["freeze_ratio"] = round(min(1.0, freeze / duration), 3)
    return out


def _parse_duration_text(text: str) -> float:
    for line in text.splitlines():
        if "Duration:" in line:
            try:
                ts = line.split("Duration:")[1].split(",")[0].strip()
                h, m, s = ts.split(":")
                return int(h) * 3600 + int(m) * 60 + float(s)
            except (ValueError, IndexError):
                return 0.0
    return 0.0


def _sum_metric(text: str, marker: str) -> float:
    total = 0.0
    for line in text.splitlines():
        if marker in line:
            try:
                total += float(line.split(marker)[1].split()[0])
            except (ValueError, IndexError):
                pass
    return total
