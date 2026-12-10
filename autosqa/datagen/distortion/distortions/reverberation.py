"""``Reverberation``: a simulated room with a target RT60."""

from __future__ import annotations

from autosqa.core.errors import ConfigError
from autosqa.core.registry import DISTORTIONS
from autosqa.datagen.distortion.base import Distortion, derived_seed, require_backend
from autosqa.datagen.distortion.distortions._audiomentations import load_audiomentations, run_transform

__all__ = ["Reverberation"]


@DISTORTIONS.register("Reverberation")
class Reverberation(Distortion):
    """Room reverberation with RT60 drawn from ``[min_rt60, max_rt60]`` seconds (audiomentations ``RoomSimulator``).

    The simulated response is longer than the input; the injector keeps the
    first ``len(span)`` samples (``length = "pad_or_trim"``), so the tail does
    not leak past the labelled interval. The ray tracer of pyroomacoustics is
    seeded per clip (:func:`~autosqa.datagen.distortion.base.derived_seed`).
    """

    name = "Reverberation"
    span = (0.2, 0.6)
    length = "pad_or_trim"
    defaults = {"min_rt60": 0.8, "max_rt60": 2.0}

    def __init__(self, **params):
        super().__init__(**params)
        lo, hi = self.params["min_rt60"], self.params["max_rt60"]
        if not 0 < lo <= hi:
            raise ConfigError(f"Reverberation needs 0 < min_rt60 <= max_rt60, got {lo} and {hi}")

    def setup(self) -> None:
        load_audiomentations("the Reverberation distortion")
        require_backend("pyroomacoustics", needed_by="the Reverberation distortion")

    def apply(self, seg, ctx):
        am = load_audiomentations("the Reverberation distortion")
        pra = require_backend("pyroomacoustics", needed_by="the Reverberation distortion")
        # RoomSimulator ray-traces by default; pyroomacoustics draws the rays from its own generator (fresh OS
        # entropy unless seeded), so seed it per clip -- the room parameters come from ctx.rng
        seed = derived_seed(ctx, self.name)
        pra.random.seed(numpy=seed, libroom=seed)
        transform = am.RoomSimulator(
            calculation_mode="rt60",
            min_target_rt60=self.params["min_rt60"],
            max_target_rt60=self.params["max_rt60"],
            p=1.0,
        )
        return run_transform(transform, seg, ctx.sr, "the Reverberation distortion")
