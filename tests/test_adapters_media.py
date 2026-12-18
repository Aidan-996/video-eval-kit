from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from PIL import Image

from video_eval.adapters import build_adapter
from video_eval.adapters.http_generic import HttpGenericAdapter, dig, render_template
from video_eval.adapters.mock import MockAdapter
from video_eval.config import ModelConfig, PollConfig
from video_eval.judges import build_judge
from video_eval.judges import frames as frames_mod
from video_eval.judges.frames import MediaToolMissingError, extract_frames, make_montage, montage_for, require_ffmpeg_for
from video_eval.probes.media import probe


def test_dig_and_template():
    obj = {"data": [{"video_url": "u"}]}
    assert dig(obj, "data.0.video_url") == "u"
    assert dig(obj, "data.0.missing") is missing_sentinel()
    assert dig(obj, "data.9.video_url") is missing_sentinel()
    assert render_template({"x": "{{prompt}} {{k}}"}, {"prompt": "p", "k": "v"}) == {"x": "p v"}


def missing_sentinel():
    from video_eval.adapters.http_generic import _MISSING

    return _MISSING


def test_http_generic_async_poll_and_download(tmp_path):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/videos" and request.method == "POST":
            body = json.loads(request.content)
            assert body == {"model": "m", "prompt": "hello"}
            return httpx.Response(200, json={"id": "job-1"})
        if request.url.path == "/videos/job-1":
            calls["n"] += 1
            if calls["n"] < 2:
                return httpx.Response(200, json={"status": "running"})
            return httpx.Response(200, json={"status": "succeeded", "output": {"video_url": "https://x/v.mp4"}})
        if request.url.path == "/v.mp4":
            return httpx.Response(200, content=b"fake-mp4-bytes")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    cfg = ModelConfig(
        name="m",
        adapter="http_generic",
        endpoint="https://api.test/videos",
        body={"model": "m", "prompt": "{{prompt}}"},
        id_path="id",
        poll=PollConfig(
            url="https://api.test/videos/{{id}}",
            status_path="status",
            video_url_path="output.video_url",
            interval=0.01,
            timeout=5,
        ),
    )
    adapter = HttpGenericAdapter(cfg, client=client)

    async def go():
        res = await adapter.generate("hello", tmp_path, "p1", {})
        await client.aclose()
        return res

    res = asyncio.run(go())
    assert res.video_path.read_bytes() == b"fake-mp4-bytes"
    assert calls["n"] == 2


def test_http_generic_sync_result(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/gen":
            return httpx.Response(200, json={"data": {"video_url": "https://x/v.mp4"}})
        return httpx.Response(200, content=b"abc")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ModelConfig(
        name="m",
        adapter="http_generic",
        endpoint="https://api.test/gen",
        body={"q": "{{prompt}}"},
        result_path="data.video_url",
    )
    adapter = HttpGenericAdapter(cfg, client=client)

    async def go():
        res = await adapter.generate("p", tmp_path, "p1", {})
        await client.aclose()
        return res

    res = asyncio.run(go())
    assert res.video_path.suffix == ".mp4"
    assert res.video_path.read_bytes() == b"abc"


def test_mock_adapter_probe_frames_and_judge(tmp_path):
    cfg = ModelConfig(name="mock-gamma", adapter="mock")
    adapter = MockAdapter(cfg)

    async def go():
        return await adapter.generate("a prompt", tmp_path, "p1", {})

    res = asyncio.run(go())
    assert res.video_path.exists()
    info = probe(res.video_path)
    assert info["ok"] is True
    assert info["width"] == 96 and info["height"] == 54
    frames = extract_frames(res.video_path, k=4)
    assert len(frames) == 4
    montage = make_montage(frames)
    assert montage.width == frames[0].width * 2

    judge = build_judge(__import__("video_eval.config", fromlist=["JudgeConfig"]).JudgeConfig(type="mock"))

    async def go_score():
        return await judge.score(res.video_path, "p", info)

    sr = asyncio.run(go_score())
    assert sr.overall is not None and 0 <= sr.overall <= 10
    assert sr.scores["audio_sync"] is None
    assert len(sr.scores) == 10
    assert montage_for(res.video_path, 4).size[0] > 0


def test_montage_no_frames():
    img = make_montage([])
    assert img.size == (320, 180)


def test_timeout_is_wired_to_adapter():
    cfg = ModelConfig(
        name="m",
        adapter="http_generic",
        endpoint="https://api.test/gen",
        body={"q": "{{prompt}}"},
        result_path="data.video_url",
    )
    adapter = build_adapter(cfg, timeout=123.0)
    assert adapter._timeout == 123.0


def test_adapter_fingerprint_changes_with_config():
    from video_eval.runner import adapter_fingerprint

    m1 = ModelConfig(
        name="m",
        adapter="http_generic",
        endpoint="https://api.test/gen",
        body={"q": "{{prompt}}"},
        result_path="data.video_url",
    )
    m2 = m1.model_copy(update={"body": {"q": "changed", "model": "v2"}})
    assert adapter_fingerprint(m1) == adapter_fingerprint(m1.model_copy())
    assert adapter_fingerprint(m1) != adapter_fingerprint(m2)


def test_missing_ffmpeg_raises_instead_of_silent_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(frames_mod, "_FFMPEG", None)
    mp4 = tmp_path / "v.mp4"
    mp4.write_bytes(b"not-a-real-video")

    with pytest.raises(MediaToolMissingError):
        require_ffmpeg_for(mp4)
    with pytest.raises(MediaToolMissingError):
        extract_frames(mp4, k=4)

    # GIF still works via Pillow without ffmpeg
    gif = tmp_path / "v.gif"
    imgs = [Image.new("RGB", (32, 18), (i * 50, 10, 10)) for i in range(4)]
    imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=100, loop=0)
    assert len(extract_frames(gif, k=2)) == 2
