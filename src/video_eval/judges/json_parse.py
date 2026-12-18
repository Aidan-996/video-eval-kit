"""Tolerant parsing helpers for LLM JSON replies and score values."""

from __future__ import annotations

import json
import re
from typing import Any


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM response (tolerant of fences/prose)."""
    if not text:
        raise ValueError("empty response")
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        val = json.loads(s)
        if isinstance(val, dict):
            return val
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    if start == -1:
        raise ValueError(f"no JSON object found in: {text[:200]}")
    end = _find_matching_brace(s, start)
    if end is None:
        raise ValueError(f"no complete JSON object found in: {text[:200]}")
    try:
        val = json.loads(s[start : end + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON in response: {e}") from e
    if isinstance(val, dict):
        return val
    raise ValueError(f"no JSON object found in: {text[:200]}")


def _find_matching_brace(s: str, start: int) -> int | None:
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def to_float(v: Any, lo: float = 0.0, hi: float = 10.0) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return max(lo, min(hi, float(v)))
    if isinstance(v, str):
        m = re.search(r"-?\d+(?:\.\d+)?", v)
        if m:
            return max(lo, min(hi, float(m.group(0))))
    return None
