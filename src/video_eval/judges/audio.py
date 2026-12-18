"""Audio transcription helper for audio-aware judging (OpenAI-compatible API)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx

from ..http_retry import request_with_retry
from .frames import MediaToolMissingError


def extract_audio_wav(video_path: Path, out_wav: Path) -> bool:
    """Extract mono 16kHz wav via ffmpeg. Returns False if no audio track / failure."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise MediaToolMissingError("音频转写需要 ffmpeg，请先安装（macOS: brew install ffmpeg）")
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(out_wav)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 0


async def transcribe_video(video_path: Path, cfg, client: httpx.AsyncClient | None = None) -> str:
    """Extract audio then call /audio/transcriptions. Returns transcript text ('' if silent)."""
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "audio.wav"
        if not extract_audio_wav(Path(video_path), wav):
            return ""
        base_url = (cfg.audio_base_url or cfg.base_url).rstrip("/")
        owns = client is None
        http = client or httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            timeout=cfg.timeout,
        )
        try:
            with wav.open("rb") as f:
                resp = await request_with_retry(
                    http,
                    "POST",
                    f"{base_url}/audio/transcriptions",
                    max_retries=cfg.max_retries,
                    data={"model": cfg.audio_model},
                    files={"file": ("audio.wav", f, "audio/wav")},
                )
            data = resp.json()
            return str(data.get("text", "")).strip()
        finally:
            if owns:
                await http.aclose()
