"""Offline mock adapter: writes a deterministic animated GIF so the full pipeline
(generation -> probe -> judge -> ranking -> report) can be tested without APIs."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image

from .base import GenerationResult, ModelAdapter


def _hash_int(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)


class MockAdapter(ModelAdapter):
    """Fake model whose 'quality' is encoded in the number of GIF frames (4-8)."""

    async def generate(self, prompt: str, out_dir: Path, stem: str, params: dict[str, Any]) -> GenerationResult:
        model = self.cfg.name
        base = _hash_int(model) % 5  # model strength 0..4
        noise = (_hash_int(f"{model}|{stem}") % 3) - 1
        level = max(0, min(4, base + noise))
        n_frames = 4 + level

        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{stem}.gif"

        r = _hash_int(f"{model}|{stem}|r") % 200 + 40
        g = _hash_int(f"{model}|{stem}|g") % 200 + 40
        b = _hash_int(f"{model}|{stem}|b") % 200 + 40
        frames = []
        for i in range(n_frames):
            shade = 40 + i * (150 // max(1, n_frames - 1))
            img = Image.new("RGB", (96, 54), (r, g, b))
            for y in range(0, 54, 6):
                for x in range(0, 96, 6):
                    img.putpixel((x, y), (shade, shade, shade))
            frames.append(img)

        frames[0].save(
            out_path,
            save_all=True,
            append_images=frames[1:],
            duration=120,
            loop=0,
        )
        return GenerationResult(
            video_path=out_path,
            meta={"mock": True, "frames": n_frames, "level": level},
        )
