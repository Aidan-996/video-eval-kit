"""Prompt builders for the VLM judge (blind: no model names included)."""

from __future__ import annotations

import json
from typing import Any

from .scheme import DIMENSIONS


def build_score_prompt(prompt: str, duration: Any, has_audio: bool) -> str:
    dims = "\n".join(f"  - {k}（{label}）：{desc}" for k, (label, desc, _w) in DIMENSIONS.items())
    example = {
        "scores": {k: (None if k in ("audio_sync", "dialogue_lipsync") else 0) for k in DIMENSIONS},
        "rationale": "一句话理由",
    }
    return f"""你是一名视频生成质量评审。下面是一段 AI 生成视频的抽样帧拼图（按时间顺序，从左到右、从上到下）。

用户提示词：
{prompt}

视频信息：时长 {duration} 秒；{'有' if has_audio else '无'}音轨。本次评审只提供画面帧，不提供音频。

请严格按以下维度打分（0-10 分，10 为最佳）：
{dims}

注意：
- 只评价你从画面中能判断的内容。
- 本次没有音频输入，audio_sync 和 dialogue_lipsync 必须填 null（不要根据画面猜测声音）。
- 只输出一个 JSON 对象，不要输出其他任何文字：
{json.dumps(example, ensure_ascii=False)}"""


def build_compare_prompt(prompt: str) -> str:
    example = {"winner": "A", "rationale": "一句话理由"}
    return f"""你是一名视频生成质量评审。下面给出同一提示词下两个 AI 生成视频的抽样帧拼图：第一张是 Video A，第二张是 Video B。

用户提示词：
{prompt}

请比较两者的整体质量（物理合理性、构图、人体结构、光照材质、一致性、镜头、文字渲染等），选出更好的一段。

只输出一个 JSON 对象，不要输出其他任何文字（winner 取 A、B 或 tie）：
{json.dumps(example, ensure_ascii=False)}"""
