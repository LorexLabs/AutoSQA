"""``Clipping``: hard clipping at a percentile of the span's own amplitude distribution."""

from __future__ import annotations

from autosqa.core.errors import ConfigError
from autosqa.core.registry import DISTORTIONS
from autosqa.datagen.distortion.base import Distortion
from autosqa.datagen.distortion.distortions._audiomentations import load_audiomentations, run_transform

__all__ = ["Clipping"]


@DISTORTIONS.register("Clipping")
class Clipping(Distortion):
    """Clip ``[min_pct, max_pct]`` percent of the samples (audiomentations ``ClippingDistortion``)."""

    name = "Clipping"
    span = (0.1, 0.4)
    defaults = {"min_pct": 10, "max_pct": 30}

    def __init__(self, **params):
        super().__init__(**params)
        lo, hi = self.params["min_pct"], self.params["max_pct"]
        if not 0 <= lo <= hi <= 100:
            raise ConfigError(f"Clipping needs 0 <= min_pct <= max_pct <= 100, got {lo} and {hi}")

    def setup(self) -> None:
        load_audiomentations("the Clipping distortion")

    def apply(self, seg, ctx):
        am = load_audiomentations("the Clipping distortion")
        transform = am.ClippingDistortion(
            min_percentile_threshold=self.params["min_pct"], max_percentile_threshold=self.params["max_pct"], p=1.0
        )
        return run_transform(transform, seg, ctx.sr, "the Clipping distortion")
