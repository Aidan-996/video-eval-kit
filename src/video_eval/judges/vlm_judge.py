"""OpenAI-compatible vision-language-model judge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from ..http_retry import request_with_retry
from .audio import transcribe_video
from .base import Judge, PairwiseResult, ScoreResult
from .frames import image_to_data_uri, montage_for
from .json_parse import parse_json_object
from .json_parse import to_float as _to_float
from .media_input import video_to_data_uri
from .scheme import AUDIO_DIMENSIONS, DIMENSIONS, weighted_overall
from .vlm_prompts import build_compare_prompt, build_score_prompt


class VLMJudge(Judge):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            timeout=cfg.timeout,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _chat(self, content: list[dict[str, Any]]) -> str:
        cfg = self.cfg
        last_err: Exception | None = None
        payload = {
            "model": cfg.model,
            "temperature": cfg.temperature,
            "messages": [{"role": "user", "content": content}],
        }
        for _ in range(cfg.max_retries + 1):
            try:
                resp = await request_with_retry(
                    self._client, "POST", "/chat/completions", max_retries=cfg.max_retries, json=payload
                )
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except (httpx.HTTPError, KeyError, IndexError, json.JSONDecodeError) as e:
                last_err = e
        raise RuntimeError(f"judge API call failed: {last_err}")

    async def score(self, video_path: Path, prompt: str, probe: dict[str, Any]) -> ScoreResult:
        cfg = self.cfg
        has_audio = bool(probe.get("has_audio"))
        transcript = None
        allow_audio = cfg.input_mode == "video" and has_audio
        if cfg.transcribe_audio and has_audio:
            transcript = await transcribe_video(video_path, cfg)
            allow_audio = allow_audio or bool(transcript)
        text = build_score_prompt(prompt, probe.get("duration"), has_audio, transcript, allow_audio)
        content = self._content_for_score(video_path, text)
        samples = [await self._score_once(content, allow_audio) for _ in range(max(1, int(cfg.repeats)))]
        repeat_scores = [s.scores for s in samples]
        if len(samples) == 1:
            return samples[0]
        return _merge_scores(samples, repeat_scores)

    def _content_for_score(self, video_path: Path, text: str) -> list[dict[str, Any]]:
        cfg = self.cfg
        if cfg.input_mode == "video":
            uri = video_to_data_uri(video_path, cfg.max_video_mb)
            part = {"type": cfg.video_part_type, cfg.video_part_type: {"url": uri}}
            return [{"type": "text", "text": text}, part]
        montage = montage_for(video_path, cfg.frames, cfg.frame_width)
        return [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": image_to_data_uri(montage)}}]

    async def _score_once(self, content: list[dict[str, Any]], allow_audio: bool) -> ScoreResult:
        obj = parse_json_object(await self._chat(content))
        raw_scores = obj.get("scores", {}) if isinstance(obj.get("scores"), dict) else {}
        scores: dict[str, float | None] = {}
        for k in DIMENSIONS:
            if k in AUDIO_DIMENSIONS and not allow_audio:
                scores[k] = None
            else:
                scores[k] = _to_float(raw_scores.get(k))
        return ScoreResult(
            scores=scores,
            overall=weighted_overall(scores),
            rationale=str(obj.get("rationale", "")),
            raw=obj,
        )

    async def compare(
        self,
        video_a: Path,
        video_b: Path,
        prompt: str,
        probe_a: dict[str, Any] | None = None,
        probe_b: dict[str, Any] | None = None,
    ) -> PairwiseResult:
        cfg = self.cfg
        text = build_compare_prompt(prompt)
        if cfg.input_mode == "video":
            content: list[dict[str, Any]] = [
                {"type": "text", "text": text},
                {"type": cfg.video_part_type, cfg.video_part_type: {"url": video_to_data_uri(video_a, cfg.max_video_mb)}},
                {"type": cfg.video_part_type, cfg.video_part_type: {"url": video_to_data_uri(video_b, cfg.max_video_mb)}},
            ]
        else:
            ma = montage_for(video_a, cfg.frames, cfg.frame_width, label="Video A")
            mb = montage_for(video_b, cfg.frames, cfg.frame_width, label="Video B")
            content = [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": image_to_data_uri(ma)}},
                {"type": "image_url", "image_url": {"url": image_to_data_uri(mb)}},
            ]
        results = [await self._compare_once(content) for _ in range(max(1, int(cfg.repeats)))]
        winners = [r.winner for r in results]
        final = winners[0] if len(winners) == 1 else _majority(winners)
        return PairwiseResult(
            winner=final,
            rationale=" | ".join(r.rationale for r in results if r.rationale),
            raw={"repeats": [r.raw for r in results], "winners": winners},
        )

    async def _compare_once(self, content: list[dict[str, Any]]) -> PairwiseResult:
        obj = parse_json_object(await self._chat(content))
        w = str(obj.get("winner", "")).strip().lower()
        if w in {"a", "video a", "1"}:
            winner = "A"
        elif w in {"b", "video b", "2"}:
            winner = "B"
        elif w in {"tie", "draw", "equal", "相同", "平局"}:
            winner = "tie"
        else:
            raise ValueError(f"unrecognized winner value: {obj.get('winner')!r}")
        return PairwiseResult(winner=winner, rationale=str(obj.get("rationale", "")), raw=obj)


def _merge_scores(samples: list[ScoreResult], repeat_scores: list[dict[str, float | None]]) -> ScoreResult:
    merged: dict[str, float | None] = {}
    for k in DIMENSIONS:
        vals = [float(v) for s in samples if (v := s.scores.get(k)) is not None]
        merged[k] = round(sum(vals) / len(vals), 3) if vals else None
    return ScoreResult(
        scores=merged,
        overall=weighted_overall(merged),
        rationale=" | ".join(s.rationale for s in samples if s.rationale),
        raw={"repeats": [s.raw for s in samples]},
        repeat_scores=repeat_scores,
    )


def _majority(winners: list[str]) -> str:
    counts = {k: winners.count(k) for k in ("A", "B", "tie")}
    top = max(counts.values())
    leaders = [k for k, v in counts.items() if v == top]
    return leaders[0] if len(leaders) == 1 else "tie"


_weighted = weighted_overall  # backward-compatible alias
