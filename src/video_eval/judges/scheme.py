"""Scoring dimensions based on common video-generation leaderboard taxonomies
(adapted from Artificial Analysis' capability list)."""

from __future__ import annotations

# key -> (label, description, weight)
DIMENSIONS: dict[str, tuple[str, str, float]] = {
    "physics": (
        "物理表现",
        "重力、碰撞、材质交互、形变、光学与因果关系是否真实合理",
        0.12,
    ),
    "composition": (
        "复杂构图",
        "属性绑定、空间关系、多物体交互、计数、时间顺序是否准确",
        0.12,
    ),
    "anatomy": (
        "人体结构",
        "步态、手部动作、表情、肢体运动是否自然，无多指/扭曲",
        0.12,
    ),
    "lighting_material": (
        "光照材质",
        "曝光、阴影、色温、材质纹理（布料/毛发/皮肤）是否可信",
        0.10,
    ),
    "multi_scene": (
        "多场景叙事",
        "跨镜头切换、蒙太奇、主体身份跨镜头一致性",
        0.10,
    ),
    "camera_control": (
        "镜头控制",
        "景别与运镜（推拉摇移、跟拍、环绕等）是否符合要求且稳定",
        0.10,
    ),
    "text_rendering": (
        "文字渲染",
        "画面中文字是否清晰、正确、排版合理（无文字时可给 8 分或 null）",
        0.08,
    ),
    "consistency": (
        "时空一致性",
        "空间连贯、遮挡关系、物体不突兀变形或闪现",
        0.12,
    ),
    "audio_sync": (
        "音画同步",
        "音效/配乐与环境、动作是否同步（无音轨时填 null）",
        0.07,
    ),
    "dialogue_lipsync": (
        "对白与口型",
        "多人对白、口型与语音是否匹配（无对白/无音轨时填 null）",
        0.07,
    ),
}

AUDIO_DIMENSIONS = ("audio_sync", "dialogue_lipsync")


def weights() -> dict[str, float]:
    return {k: v[2] for k, v in DIMENSIONS.items()}


def weighted_overall(scores: dict[str, float | None]) -> float | None:
    """Weighted mean over non-null dimensions (weights renormalize)."""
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


def rubric_text() -> str:
    lines = []
    for key, (label, desc, w) in DIMENSIONS.items():
        lines.append(f"- {key}（{label}，权重 {w:.2f}）：{desc}")
    return "\n".join(lines)
