"""How many noise events each class should get -- the one implementation.

The sampler draws classes one sample at a time with ``rng.choices(weights=...)``,
so what it produces is only visible after it has run. The distribution has to
be approved BEFORE any audio is generated, which means the report and the
sampler must share a formula rather than each having its own: the ``--dry-run``
report and the sampler both call :func:`plan_quota`.

The model is ``share(c) proportional to n_c ** alpha``, capped by how many
assignments a class can physically supply (``n_c * reuse_cap``). The cap needs
water-filling, not a single ``min()``: once a class is pinned at its capacity,
the mass it cannot absorb has to be redistributed over the classes that still
have room, which can push a second class to its own cap, and so on. Doing it
in one pass silently loses that mass and under-reports exactly the small
classes the report exists to protect.

``alpha`` is applied to whatever pooling the caller passes in: pooling at the
label space's canonical labels (rather than at finer sub-labels) is what keeps
a merged class from drawing one weight per sub-class.

"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["chance_baselines", "gini", "plan_quota", "summarise"]


def plan_quota(pool: Mapping[str, int], n_samples: int, alpha: float = 0.5, reuse_cap: int = 15) -> dict[str, float]:
    """``pool``: {class -> n_clips available in this split}. Returns {class -> events}.

    Deterministic and side-effect free, so the report and the sampler cannot disagree.
    """
    pool = {c: int(n) for c, n in pool.items() if n and n > 0}
    if not pool or n_samples <= 0:
        return {c: 0 for c in pool}
    cap = {c: n * reuse_cap for c, n in pool.items()}
    out: dict[str, float] = {c: 0 for c in pool}
    active = set(pool)
    left = int(n_samples)

    while active and left > 0:
        wsum = sum(pool[c] ** alpha for c in active)
        if wsum <= 0:
            break
        over = [c for c in active if left * (pool[c] ** alpha) / wsum > cap[c]]
        if not over:
            for c in active:
                out[c] = left * (pool[c] ** alpha) / wsum
            break
        for c in over:  # pin at capacity, then re-share the rest
            out[c] = cap[c]
            left -= cap[c]
            active.discard(c)
    return out


def summarise(quota: Mapping[str, float]) -> tuple[float, float, float, float, float]:
    """(total, min_share, median_share, max_share, max/min) -- the at-a-glance skew."""
    tot = sum(quota.values())
    if not tot:
        return 0, 0.0, 0.0, 0.0, 0.0
    sh = sorted(v / tot for v in quota.values() if v > 0)
    if not sh:
        return tot, 0.0, 0.0, 0.0, 0.0
    med = sh[len(sh) // 2]
    return tot, sh[0], med, sh[-1], (sh[-1] / sh[0] if sh[0] else float("inf"))


def gini(quota: Mapping[str, float]) -> float:
    """0 = every class equal, 1 = one class holds everything."""
    v = sorted(x for x in quota.values() if x > 0)
    n = len(v)
    if n < 2 or sum(v) <= 0:
        return 0.0
    cum = sum((i + 1) * x for i, x in enumerate(v))
    return (2.0 * cum) / (n * sum(v)) - (n + 1.0) / n


def chance_baselines(quota: Mapping[str, float]) -> tuple[float, float]:
    """(prior-matched random, majority-class) accuracy for this class distribution.

    A prior-random guesser that samples from the same distribution scores sum(p^2);
    always answering the biggest class scores max(p). Both are needed to read any
    reported accuracy -- the same model looks twice as good in a coarser label space.
    """
    tot = sum(quota.values())
    if not tot:
        return 0.0, 0.0
    p = [v / tot for v in quota.values() if v > 0]
    return sum(x * x for x in p), max(p)
