"""Config fingerprints used to invalidate generation, score and vote caches."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ..config import Config


def _stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _hash16(obj: Any) -> str:
    return hashlib.sha256(_stable_json(obj).encode("utf-8")).hexdigest()[:16]


def _file_sha(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return None


def adapter_fingerprint(model_cfg: Any) -> str:
    """Fingerprint of the adapter config so changing endpoint/body invalidates cache."""
    payload = {
        "adapter": model_cfg.adapter,
        "endpoint": model_cfg.endpoint,
        "method": model_cfg.method,
        "callback_url": model_cfg.callback_url,
        "params": model_cfg.params,
        "headers": model_cfg.headers,
        "body": model_cfg.body,
        "body_format": model_cfg.body_format,
        "files": {k: {"path": v, "sha": _file_sha(v)} for k, v in model_cfg.files.items()},
        "response_mode": model_cfg.response_mode,
        "id_path": model_cfg.id_path,
        "result_path": model_cfg.result_path,
        "result_encoding": model_cfg.result_encoding,
        "download_headers": model_cfg.download_headers,
        "poll": model_cfg.poll.model_dump() if model_cfg.poll else None,
    }
    return _hash16(payload)


def judge_fingerprint(cfg: Config) -> str:
    j = cfg.judge
    return _hash16(
        {
            "type": j.type,
            "base_url": j.base_url,
            "model": j.model,
            "frames": j.frames,
            "frame_width": j.frame_width,
            "temperature": j.temperature,
            "repeats": j.repeats,
            "input_mode": j.input_mode,
            "video_part_type": j.video_part_type,
            "transcribe_audio": j.transcribe_audio,
            "audio_model": j.audio_model,
            "audio_base_url": j.audio_base_url,
        }
    )


def score_fingerprint(prompt: str, cfg: Config) -> str:
    """Fingerprint tying a score/vote to the prompt text and judge config."""
    return _hash16({"prompt": prompt, "judge": judge_fingerprint(cfg)})
