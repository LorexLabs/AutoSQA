"""Plain-Python statistics of the evaluation: PCC, SRCC, MAE, precision / recall / F1, IoU.

Pure Python on purpose: the paper's numbers were computed with exactly these
loops, and a vectorised implementation sums in another order, which moves the
last digits. ``None`` stands for "undefined" (fewer than three pairs, a constant
series, an empty denominator) and is written as ``—`` in the tables.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = ["iou", "mae", "pcc", "prf", "ranks", "srcc"]


def pcc(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Pearson correlation; ``None`` for fewer than three pairs or a constant series."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    sy = math.sqrt(sum((b - my) ** 2 for b in ys))
    if not (sx and sy):
        return None
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True)) / (sx * sy)


def ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks, ties sharing their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def srcc(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman correlation: the Pearson correlation of the ranks."""
    if len(xs) < 3:
        return None
    return pcc(ranks(xs), ranks(ys))


def mae(pairs: Sequence[tuple[float, float]]) -> float | None:
    """Mean absolute difference of ``(reference, prediction)`` pairs."""
    return sum(abs(g - q) for g, q in pairs) / len(pairs) if pairs else None


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall and F1; 0.0 where a denominator is empty."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Intersection over union of two time spans; 0.0 when the union is empty."""
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    inter = max(0.0, hi - lo)
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0
