"""OpenAI-compatible vision-language-model judge.

Sends a montage of sampled frames (never the model name) to a chat-completions
endpoint and asks for strict JSON: rubric scores for pointwise scoring, or a
blind A/B/tie verdict for pairwise comparison.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

from ..http_retry import request_with_retry
from .base import Judge, PairwiseResult, ScoreResult
from .frames import image_to_data_uri, montage_for
from .scheme import AUDIO_DIMENSIONS, DIMENSIONS


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM response (tolerant of fences/prose)."""
    if not text:
        raise ValueError("empty response")
    s = text.strip()
    # strip ```json ... ``` fences
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        val = json.loads(s)
        if isinstance(val, dict):
            return val
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    if start == -1:
        raise ValueError(f"no JSON object found in: {text[:200]}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    val = json.loads(s[start : i + 1])
                except json.JSONDecodeError as e:
                    raise ValueError(f"invalid JSON in response: {e}") from e
                if isinstance(val, dict):
                    return val
    raise ValueError(f"no complete JSON object found in: {text[:200]}")


def _to_float(v: Any, lo: float = 0.0, hi: float = 10.0) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return max(lo, min(hi, float(v)))
    if isinstance(v, str):
        m = re.search(r"-?\d+(?:\.\d+)?", v)
        if m:
            return max(lo, min(hi, float(m.group(0))))
    return None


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
                    self._client,
                    "POST",
                    "/chat/completions",
                    max_retries=cfg.max_retries,
                    json=payload,
                )
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except (httpx.HTTPError, KeyError, IndexError, json.JSONDecodeError) as e:
                last_err = e
        raise RuntimeError(f"judge API call failed: {last_err}")

    async def score(self, video_path: Path, prompt: str, probe: dict[str, Any]) -> ScoreResult:
        cfg = self.cfg
        montage = montage_for(video_path, cfg.frames, cfg.frame_width)
        has_audio = bool(probe.get("has_audio"))
        duration = probe.get("duration")
        dims = "\n".join(
            f"  - {k}（{label}）：{desc}" for k, (label, desc, _w) in DIMENSIONS.items()
        )
        text = f"""你是一名视频生成质量评审。下面是一段 AI 生成视频的抽样帧拼图（按时间顺序，从左到右、从上到下）。

用户提示词：
{prompt}

视频信息：时长 {duration} 秒；{'有' if has_audio else '无'}音轨。本次评审只提供画面帧，不提供音频。

请严格按以下维度打分（0-10 分，10 为最佳）：
{dims}

注意：
- 只评价你从画面中能判断的内容。
- 本次没有音频输入，audio_sync 和 dialogue_lipsync 必须填 null（不要根据画面猜测声音）。
- 只输出一个 JSON 对象，不要输出其他任何文字：
{{"scores": {{"physics": 0, "composition": 0, "anatomy": 0, "lighting_material": 0, "multi_scene": 0, "camera_control": 0, "text_rendering": 0, "consistency": 0, "audio_sync": null, "dialogue_lipsync": null}}, "rationale": "一句话理由"}}"""
        content: list[dict[str, Any]] = [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": image_to_data_uri(montage)}},
        ]
        repeats = max(1, int(getattr(cfg, "repeats", 1)))
        samples: list[ScoreResult] = []
        for _ in range(repeats):
            reply = await self._chat(content)
            obj = parse_json_object(reply)
            raw_scores = obj.get("scores", {}) if isinstance(obj.get("scores"), dict) else {}
            scores: dict[str, float | None] = {}
            for k in DIMENSIONS:
                if k in AUDIO_DIMENSIONS:
                    # frame-only judge cannot evaluate audio; always null so it is
                    # excluded from weighted aggregation instead of guessed
                    scores[k] = None
                else:
                    scores[k] = _to_float(raw_scores.get(k))
            samples.append(
                ScoreResult(
                    scores=scores,
                    overall=_weighted(scores),
                    rationale=str(obj.get("rationale", "")),
                    raw=obj,
                )
            )
        if len(samples) == 1:
            return samples[0]
        merged: dict[str, float | None] = {}
        for k in DIMENSIONS:
            vals: list[float] = [float(v) for s in samples if (v := s.scores.get(k)) is not None]
            merged[k] = round(sum(vals) / len(vals), 3) if vals else None
        rationale = " | ".join(s.rationale for s in samples if s.rationale)
        return ScoreResult(
            scores=merged,
            overall=_weighted(merged),
            rationale=rationale,
            raw={"repeats": [s.raw for s in samples]},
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
        ma = montage_for(video_a, cfg.frames, cfg.frame_width, label="Video A")
        mb = montage_for(video_b, cfg.frames, cfg.frame_width, label="Video B")
        text = f"""你是一名视频生成质量评审。下面给出同一提示词下两个 AI 生成视频的抽样帧拼图：第一张是 Video A，第二张是 Video B。

用户提示词：
{prompt}

请比较两者的整体质量（物理合理性、构图、人体结构、光照材质、一致性、镜头、文字渲染、音画同步等），选出更好的一段。

只输出一个 JSON 对象，不要输出其他任何文字：
{{"winner": "A" 或 "B" 或 "tie", "rationale": "一句话理由"}}"""
        content: list[dict[str, Any]] = [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": image_to_data_uri(ma)}},
            {"type": "image_url", "image_url": {"url": image_to_data_uri(mb)}},
        ]
        repeats = max(1, int(getattr(cfg, "repeats", 1)))
        winners: list[str] = []
        raws: list[dict[str, Any]] = []
        rationales: list[str] = []
        for _ in range(repeats):
            reply = await self._chat(content)
            obj = parse_json_object(reply)
            w = str(obj.get("winner", "")).strip().lower()
            if w in {"a", "video a", "1"}:
                winner = "A"
            elif w in {"b", "video b", "2"}:
                winner = "B"
            elif w in {"tie", "draw", "equal", "相同", "平局"}:
                winner = "tie"
            else:
                raise ValueError(f"unrecognized winner value: {obj.get('winner')!r}")
            winners.append(winner)
            raws.append(obj)
            if obj.get("rationale"):
                rationales.append(str(obj.get("rationale")))
        if len(winners) == 1:
            final = winners[0]
        else:
            counts = {k: winners.count(k) for k in ("A", "B", "tie")}
            top = max(counts.values())
            leaders = [k for k, v in counts.items() if v == top]
            final = leaders[0] if len(leaders) == 1 else "tie"
        return PairwiseResult(
            winner=final,
            rationale=" | ".join(rationales),
            raw={"repeats": raws, "winners": winners},
        )


def _weighted(scores: dict[str, float | None]) -> float | None:
    total = 0.0
    wsum = 0.0
    for k, (_label, _desc, w) in DIMENSIONS.items():
        v = scores.get(k)
        if v is None:
            continue
        total += v * w
        wsum += w
    if wsum <= 0:
        return None
    return round(total / wsum, 3)
