"""Built-in noise split strategies (registry ``NOISE_SPLITS``).

``random_by_clip``
    Each clip goes to ``SPLITS[stable_bucket(clip_id, ratios, seed)]`` -- the
    MD5 bucketing of :mod:`autosqa.core.ids`, so a split never drifts when
    clips are added or removed. This is the strategy the example preset uses.
"""

from __future__ import annotations

from collections.abc import Sequence

from autosqa.core.ids import SPLITS, stable_bucket
from autosqa.datagen.noise_prep.registry import NOISE_SPLITS
from autosqa.datagen.noise_prep.types import NoiseClip

__all__ = ["RandomByClip"]


@NOISE_SPLITS.register("random_by_clip")
class RandomByClip:
    """Per-clip stable hash split."""

    def assign(self, clips: Sequence[NoiseClip], *, ratios: Sequence[float], seed: int) -> dict[str, str]:
        return {c.clip_id: SPLITS[stable_bucket(c.clip_id, ratios, seed)] for c in clips}
