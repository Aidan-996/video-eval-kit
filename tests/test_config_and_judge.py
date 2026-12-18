from __future__ import annotations

import json

import pytest
from PIL import Image

from video_eval.config import Config, JudgeConfig, expand_env, load_config
from video_eval.judges.vlm_judge import VLMJudge, _to_float, parse_json_object

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_expand_env(monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "secret123")
    data = {"a": "Bearer ${MY_TOKEN}", "b": ["x${MY_TOKEN}y"], "c": 1}
    out = expand_env(data)
    assert out == {"a": "Bearer secret123", "b": ["xsecret123y"], "c": 1}


def test_load_mock_config():
    cfg = load_config(REPO / "config.mock.yaml")
    assert [m.name for m in cfg.models] == ["mock-alpha", "mock-beta", "mock-gamma"]
    assert cfg.prompts_path.exists()
    assert cfg.output_path.name == "out_mock"


def test_http_model_requires_endpoint():
    with pytest.raises(ValueError):
        Config.model_validate({"models": [{"name": "x", "adapter": "http_generic"}]})


def test_vlm_judge_requires_key():
    with pytest.raises(ValueError):
        Config.model_validate(
            {"models": [{"name": "m", "adapter": "mock"}], "judge": {"type": "vlm", "api_key": ""}}
        )


def test_parse_json_object_variants():
    assert parse_json_object('{"winner": "A"}') == {"winner": "A"}
    assert parse_json_object('```json\n{"winner": "B", "rationale": "x"}\n```')["winner"] == "B"
    assert parse_json_object('reason: [{"winner": "tie"}]')["winner"] == "tie"
    with pytest.raises(ValueError):
        parse_json_object("no json here")
    with pytest.raises(ValueError):
        parse_json_object("")


def test_to_float():
    assert _to_float("7.5") == 7.5
    assert _to_float(12) == 10.0
    assert _to_float(None) is None
    assert _to_float(True) is None


async def test_vlm_judge_marks_audio_dims_null(tmp_path):
    # a frame-only judge must not report (hallucinated) audio scores
    gif = tmp_path / "v.gif"
    frames = [Image.new("RGB", (32, 18), (i * 40, 80, 120)) for i in range(4)]
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100, loop=0)

    judge = VLMJudge(JudgeConfig(type="vlm", api_key="test-key", frames=2, frame_width=64))
    fake_reply = json.dumps(
        {
            "scores": {
                "physics": 8,
                "composition": 7,
                "anatomy": 6,
                "lighting_material": 7,
                "multi_scene": 6,
                "camera_control": 7,
                "text_rendering": 8,
                "consistency": 7,
                "audio_sync": 9,  # judge tried to guess -> must be overridden to null
                "dialogue_lipsync": 9,
            },
            "rationale": "ok",
        }
    )

    async def fake_chat(content):
        # prompt should tell the judge there is no audio input
        assert "不提供音频" in content[0]["text"]
        # blind judging: model name must not leak into judge prompt
        assert "mock-alpha" not in content[0]["text"]
        return fake_reply

    judge._chat = fake_chat
    try:
        res = await judge.score(gif, "a prompt", {"has_audio": True, "duration": 1.0})
    finally:
        await judge.aclose()
    assert res.scores["audio_sync"] is None
    assert res.scores["dialogue_lipsync"] is None
    assert res.scores["physics"] == 8.0
    assert res.overall is not None


async def test_vlm_judge_repeats_average_and_majority(tmp_path):
    gif = tmp_path / "v.gif"
    frames = [Image.new("RGB", (32, 18), (i * 40, 80, 120)) for i in range(4)]
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100, loop=0)

    judge = VLMJudge(JudgeConfig(type="vlm", api_key="test-key", frames=2, frame_width=64, repeats=2))
    calls = {"n": 0}

    async def fake_chat(content):
        calls["n"] += 1
        val = 6 if calls["n"] == 1 else 8
        return json.dumps(
            {
                "scores": {k: val for k in (
                    "physics", "composition", "anatomy", "lighting_material", "multi_scene",
                    "camera_control", "text_rendering", "consistency", "audio_sync", "dialogue_lipsync",
                )},
                "rationale": f"r{calls['n']}",
            }
        )

    judge._chat = fake_chat
    try:
        res = await judge.score(gif, "p", {"has_audio": False, "duration": 1.0})
        assert res.scores["physics"] == 7.0
        assert len(res.raw["repeats"]) == 2
    finally:
        await judge.aclose()

    judge2 = VLMJudge(JudgeConfig(type="vlm", api_key="test-key", frames=2, frame_width=64, repeats=3))
    winners = iter(["A", "B", "A"])

    async def fake_compare_chat(content):
        return json.dumps({"winner": next(winners), "rationale": "x"})

    judge2._chat = fake_compare_chat
    try:
        pr = await judge2.compare(gif, gif, "p")
        assert pr.winner == "A"
        assert pr.raw["winners"] == ["A", "B", "A"]
    finally:
        await judge2.aclose()
