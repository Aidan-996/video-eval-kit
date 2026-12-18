"""Extract sampled frames from a video and build montage images for VLM judges."""

from __future__ import annotations

import base64
import io
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageSequence, ImageDraw

_FFMPEG = shutil.which("ffmpeg")

# Formats Pillow can read frame-by-frame without ffmpeg
PIL_IMAGE_SUFFIXES = {".gif", ".webp", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class MediaToolMissingError(RuntimeError):
    """Raised when a video needs ffmpeg but ffmpeg is not installed."""


def needs_ffmpeg(path: Path) -> bool:
    return Path(path).suffix.lower() not in PIL_IMAGE_SUFFIXES


def require_ffmpeg_for(path: Path) -> None:
    p = Path(path)
    if needs_ffmpeg(p) and not _FFMPEG:
        raise MediaToolMissingError(
            f"无法从 {p.name} 抽帧：未检测到 ffmpeg。"
            "请先安装 ffmpeg（macOS: brew install ffmpeg；Debian/Ubuntu: apt-get install ffmpeg），"
            "否则真实 mp4/webm 视频无法评审。"
        )


def extract_frames(path: Path, k: int, width: int = 320) -> list[Image.Image]:
    """Return up to k evenly spaced RGB frames."""
    if k <= 0:
        return []
    p = Path(path)
    if not p.exists():
        return []

    require_ffmpeg_for(p)

    frames: list[Image.Image] = []
    if _FFMPEG:
        frames = _extract_ffmpeg(p, k)
        if not frames:
            raise RuntimeError(f"ffmpeg 抽帧失败：{p}")
    if not frames:
        frames = _extract_pillow(p, k)

    out = []
    for f in frames[:k]:
        if f.width != width:
            h = max(1, round(f.height * width / f.width))
            f = f.resize((width, h))
        out.append(f.convert("RGB"))
    return out


def _extract_ffmpeg(path: Path, k: int) -> list[Image.Image]:
    # get duration first via ffprobe-less approach: use ffmpeg output is messy,
    # so sample by fps: duration unknown -> try with select filter using n frames.
    # Use ffprobe if present through probes helper.
    from ..probes.media import probe

    info = probe(path)
    duration = info.get("duration") or 0
    frames: list[Image.Image] = []
    try:
        if duration and duration > 0:
            for i in range(k):
                ts = duration * (i + 0.5) / k
                with tempfile.TemporaryDirectory() as td:
                    out = Path(td) / "f.png"
                    proc = subprocess.run(
                        [
                            _FFMPEG,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-ss",
                            f"{ts:.3f}",
                            "-i",
                            str(path),
                            "-frames:v",
                            "1",
                            str(out),
                        ],
                        capture_output=True,
                        timeout=60,
                        check=False,
                    )
                    if proc.returncode == 0 and out.exists():
                        frames.append(Image.open(out).convert("RGB").copy())
        else:
            # unknown duration: grab first k frames
            with tempfile.TemporaryDirectory() as td:
                pattern = str(Path(td) / "f%03d.png")
                subprocess.run(
                    [
                        _FFMPEG,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(path),
                        "-frames:v",
                        str(k),
                        pattern,
                    ],
                    capture_output=True,
                    timeout=60,
                    check=False,
                )
                for f in sorted(Path(td).glob("f*.png"))[:k]:
                    frames.append(Image.open(f).convert("RGB").copy())
    except (OSError, subprocess.SubprocessError):
        return []
    return frames


def _extract_pillow(path: Path, k: int) -> list[Image.Image]:
    try:
        with Image.open(path) as im:
            n = getattr(im, "n_frames", 1)
            if n <= k:
                return [f.convert("RGB").copy() for f in ImageSequence.Iterator(im)]
            idxs = {min(n - 1, int((i + 0.5) * n / k)) for i in range(k)}
            out = []
            for i, f in enumerate(ImageSequence.Iterator(im)):
                if i in idxs:
                    out.append(f.convert("RGB").copy())
            return out
    except Exception:
        return []


def make_montage(frames: list[Image.Image], cols: int | None = None, label: str | None = None) -> Image.Image:
    """Compose frames into a labelled grid image."""
    if not frames:
        img = Image.new("RGB", (320, 180), (20, 20, 20))
        ImageDraw.Draw(img).text((10, 10), "(no frames)", fill=(255, 255, 255))
        return img
    n = len(frames)
    if cols is None:
        cols = 2 if n <= 4 else (3 if n <= 9 else 4)
    rows = (n + cols - 1) // cols
    w, h = frames[0].size
    grid = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
    for i, f in enumerate(frames):
        r, c = divmod(i, cols)
        grid.paste(f.resize((w, h)), (c * w, r * h))
    if label:
        d = ImageDraw.Draw(grid)
        d.rectangle([0, 0, 110, 20], fill=(0, 0, 0))
        d.text((6, 4), label, fill=(255, 255, 255))
    return grid


def image_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def montage_for(path: Path, k: int, width: int = 320, label: str | None = None) -> Image.Image:
    return make_montage(extract_frames(path, k, width), label=label)
