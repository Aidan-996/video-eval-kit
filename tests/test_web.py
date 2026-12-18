from __future__ import annotations

import asyncio
import json
import threading
import urllib.request
from pathlib import Path

from video_eval.config import load_config
from video_eval.runner import run_generation
from video_eval.web import create_server

REPO = Path(__file__).resolve().parents[1]


def _cfg(tmp_path: Path):
    cfg = f"""
models:
  - name: mock-alpha
    adapter: mock
  - name: mock-beta
    adapter: mock
  - name: mock-gamma
    adapter: mock
judge:
  type: mock
run:
  prompts_file: {REPO / 'prompts' / 'prompts.jsonl'}
  output_dir: {tmp_path / 'out'}
  concurrency: 2
  n_boot: 20
  seed: 1
  duration: 10
  aspect_ratio: "16:9"
"""
    p = tmp_path / "cfg.yaml"
    p.write_text(cfg, encoding="utf-8")
    return load_config(p)


def test_web_blind_voting_flow(tmp_path):
    cfg = _cfg(tmp_path)
    asyncio.run(run_generation(cfg, limit=1))
    server = create_server(cfg, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "视频盲测投票" in html

        pair = json.loads(urllib.request.urlopen(base + "/api/pair").read().decode("utf-8"))
        assert pair["pair_id"] and pair["prompt"]
        # media endpoints serve the videos
        blob_a = urllib.request.urlopen(base + pair["a_url"]).read()
        assert blob_a[:3] == b"GIF"

        req = urllib.request.Request(
            base + "/api/vote",
            data=json.dumps({"pair_id": pair["pair_id"], "winner": "A"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
        assert res["ok"] is True

        votes = [json.loads(line) for line in (tmp_path / "out" / "votes.jsonl").read_text().splitlines() if line.strip()]
        assert len(votes) == 1
        v = votes[0]
        assert v["source"] == "human"
        assert v["winner"] in {"A", "B", "tie"}
        assert v["model_a"] < v["model_b"]

        # remaining pairs still available (3 models => 3 pairs for one prompt)
        pair2 = json.loads(urllib.request.urlopen(base + "/api/pair").read().decode("utf-8"))
        assert pair2.get("pair_id")
    finally:
        server.shutdown()
        server.server_close()
