"""SQLite-backed cache for generated videos so reruns never pay twice."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_SCHEMA = """
CREATE TABLE IF NOT EXISTS generations (
    key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    status TEXT NOT NULL,
    video_path TEXT,
    error TEXT,
    meta TEXT,
    created_at REAL NOT NULL
);
"""


def make_key(model: str, prompt_id: str, prompt: str, params: dict[str, Any] | None = None) -> str:
    payload = json.dumps(
        {"model": model, "prompt_id": prompt_id, "prompt": prompt, "params": params or {}},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class Generation:
    key: str
    model: str
    prompt_id: str
    prompt: str
    status: str  # "ok" | "error"
    video_path: str | None
    error: str | None
    meta: dict[str, Any]
    created_at: float


class Cache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def get(self, key: str) -> Generation | None:
        row = self._conn.execute("SELECT * FROM generations WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return self._row_to_gen(row)

    def put(
        self,
        key: str,
        model: str,
        prompt_id: str,
        prompt: str,
        status: str,
        video_path: str | None = None,
        error: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO generations "
            "(key, model, prompt_id, prompt, status, video_path, error, meta, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                model,
                prompt_id,
                prompt,
                status,
                video_path,
                error,
                json.dumps(meta or {}, ensure_ascii=False),
                time.time(),
            ),
        )
        self._conn.commit()

    def delete(self, key: str) -> None:
        self._conn.execute("DELETE FROM generations WHERE key = ?", (key,))
        self._conn.commit()

    def list(self, model: str | None = None, status: str | None = None) -> list[Generation]:
        q = "SELECT * FROM generations WHERE 1=1"
        args: list[Any] = []
        if model is not None:
            q += " AND model = ?"
            args.append(model)
        if status is not None:
            q += " AND status = ?"
            args.append(status)
        q += " ORDER BY model, prompt_id"
        rows = self._conn.execute(q, args).fetchall()
        return [self._row_to_gen(r) for r in rows]

    def _row_to_gen(self, row: sqlite3.Row) -> Generation:
        try:
            meta = json.loads(row["meta"] or "{}")
        except json.JSONDecodeError:
            meta = {}
        return Generation(
            key=row["key"],
            model=row["model"],
            prompt_id=row["prompt_id"],
            prompt=row["prompt"],
            status=row["status"],
            video_path=row["video_path"],
            error=row["error"],
            meta=meta,
            created_at=row["created_at"],
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Cache":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
