"""Prompt builders for the VLM judge (blind: no model names included)."""

from __future__ import annotations

import json
from typing import Any

from .scheme import DIMENSIONS


def build_score_prompt(
    prompt: str,
    duration: Any,
    has_audio: bool,
    transcript: str | None = None,
    allow_audio: bool = False,
) -> str:
    dims = "\n".join(f"  - {k}（{label}）：{desc}" for k, (label, desc, _w) in DIMENSIONS.items())
    example = {
        "scores": {k: (0 if allow_audio or k not in ("audio_sync", "dialogue_lipsync") else None) for k in DIMENSIONS},
        "rationale": "一句话理由",
    }
    audio_note = "- 只评价你从输入中能判断的内容。\n"
    if transcript is not None:
        audio_note += f"- 音频转写文本：{transcript or '（无语音内容）'}\n"
    if allow_audio:
        audio_note += "- 可结合画面与音频信息评估 audio_sync / dialogue_lipsync；无法判断时可填 null。\n"
    else:
        audio_note += "- 本次没有音频输入，audio_sync 和 dialogue_lipsync 必须填 null（不要根据画面猜测声音）。\n"
    kind = "视频" if allow_audio else "抽样帧拼图（按时间顺序）"
    return f"""你是一名视频生成质量评审。下面是一段 AI 生成视频的{kind}。

用户提示词：
{prompt}

视频信息：时长 {duration} 秒；{'有' if has_audio else '无'}音轨。

请严格按以下维度打分（0-10 分，10 为最佳）：
{dims}

注意：
{audio_note}- 只输出一个 JSON 对象，不要输出其他任何文字：
{json.dumps(example, ensure_ascii=False)}"""


def build_compare_prompt(prompt: str) -> str:
    example = {"winner": "A", "rationale": "一句话理由"}
    return f"""你是一名视频生成质量评审。下面给出同一提示词下两个 AI 生成视频：第一段是 Video A，第二段是 Video B。

用户提示词：
{prompt}

请比较两者的整体质量（物理合理性、构图、人体结构、光照材质、一致性、镜头、文字渲染等），选出更好的一段。

只输出一个 JSON 对象，不要输出其他任何文字（winner 取 A、B 或 tie）：
{json.dumps(example, ensure_ascii=False)}"""
