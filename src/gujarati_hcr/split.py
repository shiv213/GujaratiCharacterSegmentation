"""Seeded split that keeps every class in train, including classes of size 1."""

from __future__ import annotations

import random
from collections.abc import Sequence


def stratified_split(
    groups: dict[int, Sequence[object]],
    val_ratio: float = 0.2,
    seed: int = 0,
) -> tuple[list[tuple[object, int]], list[tuple[object, int]]]:
    """Split each class independently.

    A class with one item stays in train and contributes nothing to test.
    Every larger class keeps at least one train item and at least one test item.
    """

    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    rng = random.Random(seed)
    train: list[tuple[object, int]] = []
    test: list[tuple[object, int]] = []
    for label in sorted(groups):
        items = list(groups[label])
        rng.shuffle(items)
        if len(items) <= 1:
            train.extend((item, label) for item in items)
            continue
        n_test = round(len(items) * val_ratio)
        n_test = min(max(n_test, 1), len(items) - 1)
        test.extend((item, label) for item in items[:n_test])
        train.extend((item, label) for item in items[n_test:])
    return train, test
