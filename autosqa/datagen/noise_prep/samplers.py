"""Built-in sampler ``balanced_sqrt`` (registry ``NOISE_SAMPLERS``).

For every speech clip that receives noise, decide which noise clip it gets.

* split matching: speech-train draws from noise-train, val from val, test from test;
* class balance: the probability of a canonical label is proportional to
  ``n_clips ** sqrt_exponent`` (0.5 flattens the long tail without going uniform);
* reuse cap, HARD: a noise clip is never assigned to more than ``reuse_cap``
  speech clips. A label whose clips are all at the cap drops out of the draw;
* within a label, clips are drawn round-robin across its sub-labels
  (``label_id``, or the raw label when there is none), so a merged label spreads
  its draws over all of its members instead of draining the biggest one first.

The assignment loop is the reproducibility anchor of the sampling plan: it is
the loop that built the AutoSQA-1k plan (sorted iteration everywhere, one
``random.Random(seed)`` shared by all splits, ``shuffle`` per sub-label,
``choices`` per sample). The pooling key is the canonical label of the
configured label space instead of a fixed class-cut
table, which is the same thing when the space *is* that table.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import zip_longest

from autosqa.core.errors import ContractError
from autosqa.core.ids import SPLITS
from autosqa.datagen.noise_prep.quota import plan_quota
from autosqa.datagen.noise_prep.registry import NOISE_SAMPLERS
from autosqa.datagen.noise_prep.types import NoiseClip, PlanRow, SpeechClip

__all__ = ["BalancedSqrtSampler"]


@NOISE_SAMPLERS.register("balanced_sqrt")
class BalancedSqrtSampler:
    """Class-balanced (``n ** sqrt_exponent``), reuse-capped, split-matched sampling."""

    @staticmethod
    def predict(pool_sizes: Mapping[str, int], n_samples: int, *, sqrt_exponent: float, reuse_cap: int) -> dict[str, float]:
        """Expected events per label for one split (``--dry-run``); the same formula the draw follows."""
        return plan_quota(pool_sizes, n_samples, sqrt_exponent, reuse_cap)

    def plan(
        self,
        pools: Mapping[str, Mapping[str, Sequence[NoiseClip]]],
        demand: Mapping[str, Sequence[SpeechClip]],
        *,
        rng: random.Random,
        sqrt_exponent: float,
        reuse_cap: int,
    ) -> list[PlanRow]:
        if not isinstance(reuse_cap, int) or isinstance(reuse_cap, bool) or reuse_cap < 1:
            raise ContractError(f"balanced_sqrt: reuse_cap must be a positive integer, got {reuse_cap!r}")
        if not isinstance(sqrt_exponent, (int, float)) or isinstance(sqrt_exponent, bool) or sqrt_exponent < 0:
            raise ContractError(f"balanced_sqrt: sqrt_exponent must be a non-negative number, got {sqrt_exponent!r}")
        cap, expo = reuse_cap, sqrt_exponent
        rows: list[PlanRow] = []
        uses: Counter[str] = Counter()
        self.uses = uses  # exposed for the step's reuse histogram
        for s in SPLITS:
            pool = pools.get(s, {})
            classes = sorted(pool)
            speech = demand.get(s, ())
            if not classes or not speech:
                continue
            # Deterministic clip order per label, INTERLEAVED across its sub-labels.
            order: dict[str, list[str]] = {}
            for c in classes:
                by_sub: dict[str, list[str]] = defaultdict(list)
                for clip in pool[c]:
                    by_sub[clip.label_id or clip.label].append(clip.clip_id)
                subs = []
                for leaf in sorted(by_sub):
                    lst = sorted(by_sub[leaf])
                    rng.shuffle(lst)
                    subs.append(lst)
                order[c] = [x for grp in zip_longest(*subs) for x in grp if x is not None]
            ptr = {c: 0 for c in classes}
            size = {c: len(order[c]) for c in classes}
            weight = {c: size[c] ** expo for c in classes}
            remaining = {c: size[c] * cap for c in classes}  # per-class capacity

            for sc in sorted(speech, key=lambda x: (x.code, x.file_id)):
                live = [c for c in classes if weight[c] > 0 and remaining[c] > 0]
                if not live:
                    raise ContractError(
                        f"balanced_sqrt: noise capacity of split '{s}' exhausted after {len(rows)} assignments "
                        f"(reuse_cap {cap}); raise reuse_cap or add noise clips"
                    )
                c = rng.choices(live, weights=[weight[c] for c in live], k=1)[0]
                # next clip of this class that is still under the cap (round-robin)
                n = len(order[c])
                for _ in range(n):
                    cid = order[c][ptr[c] % n]
                    ptr[c] += 1
                    if uses[cid] < cap:
                        break
                else:
                    # Unreachable: `remaining` counts exactly the under-cap uses left, so a
                    # live class always has a clip under the cap. Kept as a hard check.
                    raise ContractError(f"balanced_sqrt: class '{c}' is live but has no clip under the cap")
                uses[cid] += 1
                remaining[c] -= 1
                if remaining[c] <= 0:
                    weight[c] = 0.0
                rows.append(PlanRow(sample_id=sc.sample_id, speech_split=s, noise_clip_id=cid))
        return rows
