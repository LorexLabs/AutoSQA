"""``Muffled``: a low-pass filter with a random cutoff."""

from __future__ import annotations

from autosqa.core.errors import ConfigError
from autosqa.core.registry import DISTORTIONS
from autosqa.datagen.distortion.base import Distortion
from autosqa.datagen.distortion.distortions._audiomentations import load_audiomentations, run_transform

__all__ = ["Muffled"]


@DISTORTIONS.register("Muffled")
class Muffled(Distortion):
    """Low-pass filter with the cutoff drawn from ``[min_cutoff, max_cutoff]`` Hz (audiomentations ``LowPassFilter``).

    The library draws the cutoff from the global ``numpy.random`` generator. The
    injector seeds that generator per clip before every distortion, so the
    cutoff is reproducible.
    """

    name = "Muffled"
    span = (0.3, 0.8)
    defaults = {"min_cutoff": 500, "max_cutoff": 1500}

    def __init__(self, **params):
        super().__init__(**params)
        lo, hi = self.params["min_cutoff"], self.params["max_cutoff"]
        if not 0 < lo <= hi:
            raise ConfigError(f"Muffled needs 0 < min_cutoff <= max_cutoff, got {lo} and {hi}")

    def setup(self) -> None:
        load_audiomentations("the Muffled distortion")

    def apply(self, seg, ctx):
        am = load_audiomentations("the Muffled distortion")
        transform = am.LowPassFilter(
            min_cutoff_freq=self.params["min_cutoff"], max_cutoff_freq=self.params["max_cutoff"], p=1.0
        )
        return run_transform(transform, seg, ctx.sr, "the Muffled distortion")
