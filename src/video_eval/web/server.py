"""Minimal stdlib HTTP server for human blind pairwise voting."""

from __future__ import annotations

import json
import mimetypes
import random
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..cache import Cache
from ..config import Config
from ..pipeline.battles import load_votes
from ..pipeline.fingerprints import score_fingerprint
from ..pipeline.state import artifact_paths, load_prompts


def _page_html() -> str:
    return Path(__file__).with_name("page.html").read_text(encoding="utf-8")


class VoteState:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.paths = artifact_paths(cfg)
        self.prompts = {p.id: p for p in load_prompts(cfg.prompts_path)}
        self.available: dict[str, dict[str, Path]] = {}
        with Cache(self.paths["cache"]) as cache:
            for g in cache.list(status="ok"):
                if g.video_path and Path(g.video_path).exists():
                    self.available.setdefault(g.prompt_id, {})[g.model] = Path(g.video_path)
        self.issued: set[tuple[str, str, str]] = set()
        for v in load_votes(self.paths["votes"]):
            if v.get("fingerprint") == score_fingerprint(v.get("prompt", ""), cfg):
                self.issued.add((v["prompt_id"], v["model_a"], v["model_b"]))
        self.pairs: dict[str, dict[str, Any]] = {}
        self.media: dict[str, Path] = {}
        self.lock = threading.Lock()

    def new_pair(self) -> dict[str, Any] | None:
        with self.lock:
            candidates = []
            for pid, models in self.available.items():
                if pid not in self.prompts or len(models) < 2:
                    continue
                names = sorted(models)
                for i, a in enumerate(names):
                    for b in names[i + 1 :]:
                        if (pid, a, b) not in self.issued:
                            candidates.append((pid, a, b))
            if not candidates:
                return None
            pid, a, b = random.choice(candidates)
            self.issued.add((pid, a, b))
            swap = random.random() < 0.5
            first, second = (b, a) if swap else (a, b)
            pair_id = secrets.token_hex(8)
            tok_a, tok_b = secrets.token_hex(8), secrets.token_hex(8)
            self.media[tok_a] = self.available[pid][first]
            self.media[tok_b] = self.available[pid][second]
            self.pairs[pair_id] = {"pid": pid, "a": a, "b": b, "first": first, "second": second}
            return {
                "pair_id": pair_id,
                "prompt_id": pid,
                "prompt": self.prompts[pid].prompt,
                "a_url": f"/media/{tok_a}",
                "b_url": f"/media/{tok_b}",
            }

    def record_vote(self, pair_id: str, winner: str) -> dict[str, Any]:
        with self.lock:
            rec = self.pairs.pop(pair_id, None)
            if rec is None:
                raise KeyError("unknown pair_id")
            if winner not in {"A", "B", "tie", "skip"}:
                raise ValueError("winner must be A, B, tie or skip")
            if winner == "skip":
                return {"ok": True, "skipped": True}
            chosen = {"A": rec["first"], "B": rec["second"], "tie": "tie"}[winner]
            outcome = "A" if chosen == rec["a"] else ("B" if chosen == rec["b"] else "tie")
            p = self.prompts[rec["pid"]]
            vote = {
                "prompt_id": p.id,
                "prompt": p.prompt,
                "use_case": p.use_case,
                "capability": p.capability,
                "model_a": rec["a"],
                "model_b": rec["b"],
                "winner": outcome,
                "presentation": {"first": rec["first"], "second": rec["second"]},
                "fingerprint": score_fingerprint(p.prompt, self.cfg),
                "source": "human",
                "rationale": "",
                "ts": time.time(),
            }
            with self.paths["votes"].open("a", encoding="utf-8") as f:
                f.write(json.dumps(vote, ensure_ascii=False) + "\n")
            return {"ok": True}


def _handler(state: VoteState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # quiet
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, _page_html().encode("utf-8"), "text/html; charset=utf-8")
            elif self.path.startswith("/api/pair"):
                pair = state.new_pair()
                self._json(200, pair if pair is not None else {"done": True})
            elif self.path.startswith("/media/"):
                tok = self.path.split("/media/", 1)[1].split("?")[0]
                path = state.media.get(tok)
                if not path or not path.exists():
                    self._json(404, {"error": "not found"})
                    return
                ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                self._send(200, path.read_bytes(), ctype)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/vote":
                self._json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                res = state.record_vote(str(payload["pair_id"]), str(payload["winner"]))
            except (KeyError, ValueError, json.JSONDecodeError) as e:
                self._json(400, {"error": str(e)})
                return
            self._json(200, res)

    return Handler


def create_server(cfg: Config, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    state = VoteState(cfg)
    return ThreadingHTTPServer((host, port), _handler(state))
