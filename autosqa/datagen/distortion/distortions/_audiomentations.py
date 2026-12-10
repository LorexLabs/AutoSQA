"""Shared plumbing of the four built-ins that wrap an ``audiomentations`` transform.

``audiomentations`` draws its parameters from the *global* :mod:`random` module
(and, for the low-pass cutoff, from the global ``numpy.random``). The injector
seeds both per clip before a distortion runs, so the draws are reproducible;
``ctx.rng`` is that same global generator, which keeps the order of the draws
identical whether a number is drawn here or inside the library.

A transform is always run through ``Compose([transform])``, never called
directly: ``Compose`` consumes one draw of its own (its ``p`` check) before the
transform draws, and the released data was produced that way.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from autosqa.datagen.distortion.base import jsonable, require_backend

__all__ = ["load_audiomentations", "run_transform"]


def load_audiomentations(needed_by: str) -> Any:
    return require_backend("audiomentations", needed_by=needed_by)


def run_transform(transform: Any, seg: np.ndarray, sr: int, needed_by: str) -> tuple[np.ndarray, dict]:
    """Apply one transform through ``Compose``; return the output and the parameters it drew."""
    am = load_audiomentations(needed_by)
    aug = am.Compose([transform])
    out = aug(samples=seg, sample_rate=sr)
    drawn = dict(getattr(aug.transforms[0], "parameters", {}) or {})
    drawn.pop("should_apply", None)
    return np.asarray(out, dtype=np.float32), jsonable(drawn)
