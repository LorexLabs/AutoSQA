"""``Monotone prosody``: flatten the F0 contour with the WORLD vocoder (needs pyworld)."""

from __future__ import annotations

import numpy as np

from autosqa.core.errors import ConfigError
from autosqa.core.registry import DISTORTIONS
from autosqa.datagen.distortion.base import Distortion, match_length, require_backend

__all__ = ["MonotoneProsody"]

_NEEDED_BY = "the 'Monotone prosody' distortion"


@DISTORTIONS.register("Monotone prosody")
class MonotoneProsody(Distortion):
    """WORLD analysis, F0 deviations from the mean multiplied by ``f0_var_alpha``, re-synthesis.

    ``f0_var_alpha = 1`` leaves the intonation alone, ``0`` makes it perfectly
    flat. Without pyworld the run stops in ``setup()``; nothing is ever labelled
    "Monotone prosody" without having been processed.
    """

    name = "Monotone prosody"
    span = (0.5, 1.0)
    defaults = {"f0_var_alpha": 0.4}

    def __init__(self, **params):
        super().__init__(**params)
        alpha = self.params["f0_var_alpha"]
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0 <= alpha <= 1.0:
            raise ConfigError(f"Monotone prosody: f0_var_alpha must lie in [0, 1], got {alpha!r}")

    def setup(self) -> None:
        require_backend("pyworld", needed_by=_NEEDED_BY)

    def apply(self, seg, ctx):
        pw = require_backend("pyworld", needed_by=_NEEDED_BY)
        alpha = float(self.params["f0_var_alpha"])
        x = seg.astype("float64")
        f0, t = pw.harvest(x, ctx.sr)
        sp = pw.cheaptrick(x, f0, t, ctx.sr)
        ap = pw.d4c(x, f0, t, ctx.sr)
        voiced = f0 > 0
        f0_new = f0.copy()
        if voiced.sum() > 0:
            mean_f0 = float(f0[voiced].mean())
            f0_new[voiced] = mean_f0 + (f0[voiced] - mean_f0) * alpha
        y = pw.synthesize(f0_new, sp, ap, ctx.sr)
        y = match_length(np.asarray(y, dtype="float32"), len(seg))
        return y.astype("float32"), {"f0_var_alpha": alpha}
