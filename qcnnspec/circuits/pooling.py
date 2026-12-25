from __future__ import annotations

POOLING_KINDS = ("trace", "measure_cond", "none")


def pool_indices(active: list[int], stride: int) -> tuple[list[int], list[int]]:
    kept = list(active[::stride])
    discarded = [q for q in active if q not in kept]
    return kept, discarded


def pool_pairs(active: list[int], stride: int) -> list[tuple[int, int]]:
    pairs = []
    for j, q in enumerate(active):
        if j % stride != 0:
            pairs.append((q, active[(j // stride) * stride]))
    return pairs


def pooling_param_count(pooling: str) -> int:
    return 6 if pooling == "measure_cond" else 0
