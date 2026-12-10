"""``Pitch``: shift the pitch of the span up or down by a few semitones."""

from __future__ import annotations

from autosqa.core.errors import ConfigError
from autosqa.core.registry import DISTORTIONS
from autosqa.datagen.distortion.base import Distortion
from autosqa.datagen.distortion.distortions._audiomentations import load_audiomentations, run_transform

__all__ = ["Pitch"]


@DISTORTIONS.register("Pitch")
class Pitch(Distortion):
    """Pitch shift by ``+-[min_semitones_abs, max_semitones_abs]`` semitones (audiomentations ``PitchShift``).

    The direction is a coin flip drawn before the amount, so the shift is never
    close to zero. ``method`` is passed explicitly because the library default
    changed between releases.
    """

    name = "Pitch"
    span = (0.5, 1.0)
    length = "pad_or_trim"
    defaults = {"min_semitones_abs": 1.5, "max_semitones_abs": 4.0, "method": "signalsmith_stretch"}

    def __init__(self, **params):
        super().__init__(**params)
        lo, hi = self.params["min_semitones_abs"], self.params["max_semitones_abs"]
        if not 0 < lo <= hi:
            raise ConfigError(f"Pitch needs 0 < min_semitones_abs <= max_semitones_abs, got {lo} and {hi}")

    def setup(self) -> None:
        load_audiomentations("the Pitch distortion")

    def apply(self, seg, ctx):
        am = load_audiomentations("the Pitch distortion")
        lo, hi = self.params["min_semitones_abs"], self.params["max_semitones_abs"]
        if ctx.rng.random() > 0.5:
            transform = am.PitchShift(min_semitones=lo, max_semitones=hi, method=self.params["method"], p=1.0)
        else:
            transform = am.PitchShift(min_semitones=-hi, max_semitones=-lo, method=self.params["method"], p=1.0)
        return run_transform(transform, seg, ctx.sr, "the Pitch distortion")
