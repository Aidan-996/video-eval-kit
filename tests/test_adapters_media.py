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
from video_eval.judges.frames import (
    MediaToolMissingError,
    extract_frames,
    make_montage,
    montage_for,
    require_ffmpeg_for,
)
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


def test_http_retry_honours_retry_after():
    from video_eval.http_retry import parse_retry_after, request_with_retry

    assert parse_retry_after("12") == 12.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("not-a-date") is None

    calls = {"n": 0}
    slept: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "7"}, json={"error": "rate"})
        return httpx.Response(200, json={"ok": True})

    async def fake_sleep(delay: float) -> None:
        slept.append(delay)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await request_with_retry(
                client, "POST", "https://api.test/x", max_retries=2, sleep=fake_sleep, json={}
            )

    resp = asyncio.run(go())
    assert resp.status_code == 200
    assert calls["n"] == 2
    assert slept == [7.0]


def test_http_generic_form_params_and_base64(tmp_path):
    import base64

    payload = b"base64-video-bytes"
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["query"] = dict(request.url.params)
        seen["content_type"] = request.headers.get("content-type", "")
        seen["body"] = request.content.decode()
        return httpx.Response(200, json={"data": {"b64": base64.b64encode(payload).decode()}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ModelConfig(
        name="m",
        adapter="http_generic",
        endpoint="https://api.test/gen",
        params={"style": "{{prompt}}"},
        body={"prompt": "{{prompt}}", "duration": "10"},
        body_format="form",
        result_path="data.b64",
        result_encoding="base64",
    )
    adapter = HttpGenericAdapter(cfg, client=client)

    async def go():
        res = await adapter.generate("hello", tmp_path, "p1", {})
        await client.aclose()
        return res

    res = asyncio.run(go())
    assert res.video_path.read_bytes() == payload
    assert seen["query"] == {"style": "hello"}
    assert "application/x-www-form-urlencoded" in str(seen["content_type"])
    assert "prompt=hello" in str(seen["body"])


def test_http_generic_binary_response(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"raw-mp4", headers={"content-type": "video/mp4"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ModelConfig(
        name="m",
        adapter="http_generic",
        endpoint="https://api.test/gen",
        response_mode="binary",
        result_path="unused",
    )
    adapter = HttpGenericAdapter(cfg, client=client)

    async def go():
        res = await adapter.generate("hello", tmp_path, "p1", {})
        await client.aclose()
        return res

    res = asyncio.run(go())
    assert res.video_path.read_bytes() == b"raw-mp4"
    assert res.meta["response_mode"] == "binary"


def test_http_generic_multipart(tmp_path):
    img = tmp_path / "in.png"
    img.write_bytes(b"fake-image-bytes")
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v.mp4":
            return httpx.Response(200, content=b"vid")
        seen["content_type"] = request.headers.get("content-type", "")
        seen["body"] = request.content
        return httpx.Response(200, json={"data": {"url": "https://x/v.mp4"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ModelConfig(
        name="m",
        adapter="http_generic",
        endpoint="https://api.test/gen",
        body={"prompt": "{{prompt}}"},
        body_format="multipart",
        files={"image": str(img)},
        result_path="data.url",
    )
    adapter = HttpGenericAdapter(cfg, client=client)

    async def go():
        res = await adapter.generate("hello", tmp_path, "p1", {})
        await client.aclose()
        return res

    res = asyncio.run(go())
    assert res.video_path.read_bytes() == b"vid"
    assert "multipart/form-data" in str(seen["content_type"])
    body = bytes(seen["body"])
    assert b'name="prompt"' in body and b"hello" in body
    assert b'filename="in.png"' in body and b"fake-image-bytes" in body


def test_http_generic_sse_poll(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/videos":
            return httpx.Response(200, json={"id": "j1"})
        if request.url.path == "/events/j1":
            body = (
                b'data: {"status": "running"}\n\n'
                b'data: {"status": "succeeded", "video_url": "https://x/v.mp4"}\n\n'
            )
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
        if request.url.path == "/v.mp4":
            return httpx.Response(200, content=b"sse-video")
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ModelConfig(
        name="m",
        adapter="http_generic",
        endpoint="https://api.test/videos",
        body={"prompt": "{{prompt}}"},
        id_path="id",
        poll=PollConfig(
            url="https://api.test/events/{{id}}",
            mode="sse",
            status_path="status",
            video_url_path="video_url",
            timeout=5,
        ),
    )
    adapter = HttpGenericAdapter(cfg, client=client)

    async def go():
        res = await adapter.generate("hello", tmp_path, "p1", {})
        await client.aclose()
        return res

    res = asyncio.run(go())
    assert res.video_path.read_bytes() == b"sse-video"


def test_http_generic_timeout_cancels_job(tmp_path):
    called = {"cancel": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/videos":
            return httpx.Response(200, json={"id": "j1"})
        if request.url.path == "/cancel/j1":
            called["cancel"] += 1
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/jobs/j1":
            return httpx.Response(200, json={"status": "running"})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ModelConfig(
        name="m",
        adapter="http_generic",
        endpoint="https://api.test/videos",
        body={"prompt": "{{prompt}}"},
        id_path="id",
        poll=PollConfig(
            url="https://api.test/jobs/{{id}}",
            cancel_url="https://api.test/cancel/{{id}}",
            cancel_method="DELETE",
            status_path="status",
            video_url_path="video_url",
            interval=0.01,
            timeout=0.05,
        ),
    )
    adapter = HttpGenericAdapter(cfg, client=client)

    async def go():
        try:
            await adapter.generate("hello", tmp_path, "p1", {})
        finally:
            await client.aclose()

    with pytest.raises(TimeoutError):
        asyncio.run(go())
    assert called["cancel"] == 1


def test_callback_url_template(tmp_path):
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/gen":
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={"data": {"url": "https://x/v.mp4"}})
        return httpx.Response(200, content=b"vid")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ModelConfig(
        name="m",
        adapter="http_generic",
        endpoint="https://api.test/gen",
        callback_url="https://cb.test/hook",
        body={"prompt": "{{prompt}}", "cb": "{{callback_url}}"},
        result_path="data.url",
    )
    adapter = HttpGenericAdapter(cfg, client=client)

    async def go():
        res = await adapter.generate("hello", tmp_path, "p1", {})
        await client.aclose()
        return res

    asyncio.run(go())
    assert seen["body"] == {"prompt": "hello", "cb": "https://cb.test/hook"}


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
