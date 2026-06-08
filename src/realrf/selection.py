from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import TypeVar

T = TypeVar("T")


def stable_rank(value: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def select_fraction(
    items: Iterable[T],
    *,
    fraction: float,
    seed: int,
    identity: Callable[[T], str],
    group: Callable[[T], str],
) -> list[T]:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    grouped: dict[str, list[T]] = defaultdict(list)
    for item in items:
        grouped[group(item)].append(item)

    selected: list[T] = []
    for group_name in sorted(grouped):
        candidates = sorted(
            grouped[group_name],
            key=lambda item: (stable_rank(identity(item), seed), identity(item)),
        )
        count = max(1, int(round(len(candidates) * fraction)))
        selected.extend(candidates[:count])
    return selected


def split_grouped_items(
    items: Iterable[T],
    *,
    seed: int,
    identity: Callable[[T], str],
    group: Callable[[T], str],
    train_fraction: float,
    val_fraction: float,
) -> dict[str, str]:
    grouped: dict[str, list[T]] = defaultdict(list)
    for item in items:
        grouped[group(item)].append(item)

    assignments: dict[str, str] = {}
    for group_name in sorted(grouped):
        candidates = sorted(
            grouped[group_name],
            key=lambda item: (stable_rank(identity(item), seed + 1), identity(item)),
        )
        n_items = len(candidates)
        if n_items == 1:
            sizes = (1, 0, 0)
        elif n_items == 2:
            sizes = (1, 0, 1)
        else:
            n_train = max(1, math.floor(n_items * train_fraction))
            n_val = max(1, math.floor(n_items * val_fraction))
            if n_train + n_val >= n_items:
                n_train = n_items - 2
                n_val = 1
            sizes = (n_train, n_val, n_items - n_train - n_val)

        boundaries = (sizes[0], sizes[0] + sizes[1])
        for index, item in enumerate(candidates):
            split = "train" if index < boundaries[0] else "val"
            if index >= boundaries[1]:
                split = "test"
            assignments[identity(item)] = split
    return assignments
