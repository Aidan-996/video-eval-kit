from __future__ import annotations

import asyncio
import json

import httpx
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
        assert "没有音频输入" in content[0]["text"]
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
        assert len(res.repeat_scores) == 2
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


async def test_vlm_judge_video_input_mode(tmp_path):
    mp4 = tmp_path / "v.mp4"
    mp4.write_bytes(b"fake-video-bytes")
    judge = VLMJudge(JudgeConfig(type="vlm", api_key="k", input_mode="video", video_part_type="video_url"))
    captured: list[dict] = []

    async def fake_chat(content):
        captured.append(content)
        return json.dumps(
            {
                "scores": {k: 7 for k in (
                    "physics", "composition", "anatomy", "lighting_material", "multi_scene",
                    "camera_control", "text_rendering", "consistency", "audio_sync", "dialogue_lipsync",
                )},
                "rationale": "ok",
            }
        )

    judge._chat = fake_chat
    try:
        res = await judge.score(mp4, "a prompt", {"has_audio": False, "duration": 1.0})
    finally:
        await judge.aclose()
    assert res.scores["physics"] == 7.0
    assert res.scores["audio_sync"] is None
    assert captured and any(part.get("type") == "video_url" for part in captured[0])
    assert captured[0][1]["video_url"]["url"].startswith("data:video/mp4;base64,")


async def test_vlm_judge_transcript_allows_audio_scoring(tmp_path, monkeypatch):
    gif = tmp_path / "v.gif"
    frames = [Image.new("RGB", (32, 18), (10, 20, 30)) for _ in range(3)]
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100, loop=0)
    judge = VLMJudge(JudgeConfig(type="vlm", api_key="k", frames=2, frame_width=64, transcribe_audio=True))
    prompts: list[str] = []

    async def fake_transcribe(path, cfg):
        return "你好世界"

    monkeypatch.setattr("video_eval.judges.vlm_judge.transcribe_video", fake_transcribe)

    async def fake_chat(content):
        prompts.append(content[0]["text"])
        return json.dumps(
            {
                "scores": {k: 6 for k in (
                    "physics", "composition", "anatomy", "lighting_material", "multi_scene",
                    "camera_control", "text_rendering", "consistency", "audio_sync", "dialogue_lipsync",
                )},
                "rationale": "ok",
            }
        )

    judge._chat = fake_chat
    try:
        res = await judge.score(gif, "p", {"has_audio": True, "duration": 1.0})
    finally:
        await judge.aclose()
    assert "你好世界" in prompts[0]
    assert res.scores["audio_sync"] == 6.0
    assert res.scores["dialogue_lipsync"] == 6.0


def test_video_to_data_uri_and_transcribe(tmp_path, monkeypatch):
    from video_eval.judges.audio import transcribe_video
    from video_eval.judges.media_input import video_to_data_uri

    mp4 = tmp_path / "v.mp4"
    mp4.write_bytes(b"abc")
    uri = video_to_data_uri(mp4)
    assert uri.startswith("data:video/mp4;base64,")
    with pytest.raises(ValueError):
        video_to_data_uri(mp4, max_mb=0.000001)

    def fake_extract(video_path, out_wav):
        out_wav.write_bytes(b"RIFFfakewav")
        return True

    monkeypatch.setattr("video_eval.judges.audio.extract_audio_wav", fake_extract)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/transcriptions"
        assert b'filename="audio.wav"' in request.content
        return httpx.Response(200, json={"text": "hello audio"})

    async def go():
        client = httpx.AsyncClient(base_url="https://api.test/v1", transport=httpx.MockTransport(handler))
        try:
            return await transcribe_video(mp4, JudgeConfig(type="vlm", api_key="k"), client=client)
        finally:
            await client.aclose()

    assert asyncio.run(go()) == "hello audio"
