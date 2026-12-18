"""Pairwise battle planning: connectivity-aware pair selection per prompt."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from ..cache import Generation
from .state import Prompt


def plan_pairs(
    prompts: list[Prompt],
    model_names: list[str],
    gens: dict[tuple[str, str], Generation],
    seen: set[tuple[str, str, str]],
    existing_votes: list[dict[str, Any]],
    max_pairs: int,
    seed: int,
) -> list[tuple[Prompt, str, str, bool]]:
    """Pick pairs per prompt, prioritising pairs that connect model components.

    Existing comparisons (same fingerprint) union components first; a
    spanning-forest pass then fills disconnected slots before random fill, so
    the Elo comparison graph stays connected whenever the prompt/quotas allow.
    """
    parent = {m: m for m in model_names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    for v in existing_votes:
        a, b = v.get("model_a"), v.get("model_b")
        if a in parent and b in parent:
            union(a, b)

    combos = _candidate_pairs(prompts, model_names, gens, seen, seed)
    chosen = _spanning_pass(prompts, combos, max_pairs, find, union)
    return _finalize_pairs(prompts, chosen, seed)


def _candidate_pairs(
    prompts: list[Prompt],
    model_names: list[str],
    gens: dict[tuple[str, str], Generation],
    seen: set[tuple[str, str, str]],
    seed: int,
) -> dict[str, list[tuple[str, str]]]:
    combos: dict[str, list[tuple[str, str]]] = {}
    for p in prompts:
        available = sorted(m for m in model_names if (m, p.id) in gens)
        c = [(a, b) for i, a in enumerate(available) for b in available[i + 1 :]]
        c = [pair for pair in c if (p.id, pair[0], pair[1]) not in seen]
        random.Random(f"{seed}|{p.id}").shuffle(c)
        combos[p.id] = c
    return combos


def _spanning_pass(prompts, combos, max_pairs, find, union) -> dict[str, list[tuple[str, str]]]:
    quota = {p.id: max(0, int(max_pairs)) for p in prompts}
    chosen: dict[str, list[tuple[str, str]]] = defaultdict(list)
    remaining = {pid: list(c) for pid, c in combos.items()}

    progress = True
    while progress:
        progress = False
        for p in prompts:
            if quota[p.id] <= 0 or not remaining[p.id]:
                continue
            for i, (a, b) in enumerate(remaining[p.id]):
                if find(a) != find(b):
                    union(a, b)
                    chosen[p.id].append((a, b))
                    remaining[p.id].pop(i)
                    quota[p.id] -= 1
                    progress = True
                    break

    for p in prompts:
        while quota[p.id] > 0 and remaining[p.id]:
            chosen[p.id].append(remaining[p.id].pop(0))
            quota[p.id] -= 1
    return chosen


def _finalize_pairs(prompts, chosen, seed) -> list[tuple[Prompt, str, str, bool]]:
    rng = random.Random(seed)
    pairs: list[tuple[Prompt, str, str, bool]] = []
    for p in prompts:
        for a, b in chosen.get(p.id, []):
            pairs.append((p, a, b, rng.random() < 0.5))
    return pairs
