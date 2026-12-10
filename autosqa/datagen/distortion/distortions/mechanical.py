"""``Mechanical/electric``: bit-depth reduction plus ring modulation. Pure numpy."""

from __future__ import annotations

import numpy as np

from autosqa.core.errors import ConfigError
from autosqa.core.registry import DISTORTIONS
from autosqa.datagen.distortion.base import Distortion

__all__ = ["MechanicalElectric"]


@DISTORTIONS.register("Mechanical/electric")
class MechanicalElectric(Distortion):
    """Quantise to ``bit_depth`` bits, then blend with a ring-modulated copy.

    The carrier frequency is drawn from ``[ring_freq_min, ring_freq_max]`` Hz;
    ``ring_mix`` is the share of the modulated signal in the output.
    """

    name = "Mechanical/electric"
    span = (0.3, 0.8)
    defaults = {"bit_depth": 6, "ring_freq_min": 50, "ring_freq_max": 200, "ring_mix": 0.5}

    def __init__(self, **params):
        super().__init__(**params)
        p = self.params
        if isinstance(p["bit_depth"], bool) or not isinstance(p["bit_depth"], int) or not 1 <= p["bit_depth"] <= 16:
            raise ConfigError(f"Mechanical/electric: bit_depth must be an integer in [1, 16], got {p['bit_depth']!r}")
        if not 0 < p["ring_freq_min"] <= p["ring_freq_max"]:
            raise ConfigError(
                f"Mechanical/electric needs 0 < ring_freq_min <= ring_freq_max, got {p['ring_freq_min']} and {p['ring_freq_max']}"
            )
        if not 0.0 <= p["ring_mix"] <= 1.0:
            raise ConfigError(f"Mechanical/electric: ring_mix must lie in [0, 1], got {p['ring_mix']!r}")

    def apply(self, seg, ctx):
        bits = int(self.params["bit_depth"])
        levels = float(2**bits)
        q = np.round(seg.astype("float32") * levels) / levels
        f = ctx.rng.uniform(float(self.params["ring_freq_min"]), float(self.params["ring_freq_max"]))
        tt = np.arange(len(seg), dtype="float32") / ctx.sr
        carrier = np.sin(2 * np.pi * f * tt).astype("float32")
        mix = float(self.params["ring_mix"])
        out = (1.0 - mix) * q + mix * (q * carrier)
        return out.astype("float32"), {"bit_depth": bits, "ring_freq": round(f, 1), "ring_mix": mix}
