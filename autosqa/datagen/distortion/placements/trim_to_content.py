"""``trim_to_content``: the injected interval is the noise clip's own sound.

The rule, in the order the random draws are consumed:

1. Trim the noise clip to its content: from its first to its last 10 ms frame
   that lies within ``|trim_rel_db|`` dB of its loudest frame, plus ``trim_pad``
   seconds on either side (so an onset transient or a decay tail survives).
2. The event lasts as long as the trimmed clip. Only when that is longer than
   the speech clip, the duration is drawn as ``uniform(long_source_ratio) x
   speech duration`` (one draw): forcing "the whole utterance" every time would
   pin the onset at zero and reward a model for always answering the whole clip.
3. The start inside the speech clip is drawn uniformly
   (:func:`~autosqa.datagen.distortion.base.time_bounds`: two draws, none when
   the event fills the clip).
4. The slice is cut from a random offset inside the trimmed clip (one
   ``randint``; the offset is 0 whenever the slice needs the whole trimmed
   clip), so a long clip used several times does not repeat the same audio.

There is no tiling and no minimum duration beyond ``safety_min`` (a guard
against an empty slice).

Two optional refinements, both off by default:

``retrim_slice: true``
    After the slice is chosen, its own leading and trailing frames below
    ``trim_rel_db`` (relative to the *slice's* loudest frame) are cut, without
    padding, and the event describes the audible part only. A slice cut at a
    random offset from a long clip can begin or end in a quiet passage; the
    padding of step 1 also leaves up to ``trim_pad`` seconds of near-silence at
    either end. No random draw is consumed, so everything after the placement
    is unchanged.
``min_active_ratio: r`` (with ``max_redraws: n``)
    The share of active frames of the final slice must be at least ``r``;
    otherwise the injector draws the placement again, up to ``n`` times, from a
    separate per-clip random stream (the main stream is not touched), and
    reports the clip as unplaceable when every attempt fails.
"""

from __future__ import annotations

import random

import numpy as np

from autosqa.core.errors import ConfigError
from autosqa.core.registry import PLACEMENTS
from autosqa.datagen.distortion.base import Span, time_bounds
from autosqa.datagen.distortion.mixing import DEFAULT_FRAME, NumpyDSP, active_ratio, active_span

__all__ = ["TrimToContent"]


def _number(value, key, *, lo=None, hi=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"trim_to_content: {key} must be a number, got {value!r}")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        bounds = f"[{'-inf' if lo is None else lo}, {'inf' if hi is None else hi}]"
        raise ConfigError(f"trim_to_content: {key} must lie in {bounds}, got {value!r}")
    return float(value)


@PLACEMENTS.register("trim_to_content")
class TrimToContent:
    """See the module docstring. ``trim_rel_db``, ``trim_pad`` and ``long_source_ratio`` are required."""

    def __init__(
        self,
        *,
        trim_rel_db: float,
        trim_pad: float,
        long_source_ratio: list[float],
        safety_min: float = 0.05,
        frame: float = DEFAULT_FRAME,
        retrim_slice: bool = False,
        min_active_ratio: float = 0.0,
        max_redraws: int | None = None,
    ):
        self.trim_rel_db = _number(trim_rel_db, "trim_rel_db", hi=0.0)
        if self.trim_rel_db == 0.0:
            raise ConfigError("trim_to_content: trim_rel_db must be negative (dB under the loudest frame)")
        self.trim_pad = _number(trim_pad, "trim_pad", lo=0.0)
        ratio = long_source_ratio
        if not isinstance(ratio, (list, tuple)) or len(ratio) != 2:
            raise ConfigError(f"trim_to_content: long_source_ratio must be [lo, hi], got {ratio!r}")
        lo, hi = (_number(v, "long_source_ratio", lo=0.0, hi=1.0) for v in ratio)
        if not 0.0 < lo <= hi:
            raise ConfigError(f"trim_to_content: long_source_ratio needs 0 < lo <= hi <= 1, got {ratio!r}")
        self.long_source_ratio = (lo, hi)
        self.safety_min = _number(safety_min, "safety_min", lo=0.0)
        if self.safety_min <= 0.0:
            raise ConfigError("trim_to_content: safety_min must be positive")
        self.frame = _number(frame, "frame", lo=0.0)
        if self.frame <= 0.0:
            raise ConfigError("trim_to_content: frame must be positive")
        if not isinstance(retrim_slice, bool):
            raise ConfigError(f"trim_to_content: retrim_slice must be true or false, got {retrim_slice!r}")
        self.retrim_slice = retrim_slice
        self.min_active_ratio = _number(min_active_ratio, "min_active_ratio", lo=0.0, hi=1.0)
        if self.min_active_ratio > 0.0 and max_redraws is None:
            raise ConfigError("trim_to_content: min_active_ratio > 0 needs max_redraws (how many times a clip is re-drawn)")
        if max_redraws is not None and (isinstance(max_redraws, bool) or not isinstance(max_redraws, int) or max_redraws < 0):
            raise ConfigError(f"trim_to_content: max_redraws must be a non-negative integer, got {max_redraws!r}")
        self.max_redraws = int(max_redraws or 0)
        self.dsp = NumpyDSP()

    def setup(self, dsp) -> None:
        """Use the run's DSP backend for the level measurements."""
        self.dsp = dsp

    def place(self, speech_dur: float, noise: np.ndarray, sr: int, rng: random.Random) -> Span:
        t0, t1 = self.dsp.content_bounds(noise, sr, self.trim_rel_db, self.trim_pad, self.frame, self.safety_min)
        n_len = t1 - t0
        src_sec = n_len / float(sr)
        lo, hi = self.long_source_ratio
        if src_sec > speech_dur:
            span = rng.uniform(float(lo), float(hi)) * speech_dur
        else:
            span = src_sec
        span = max(self.safety_min, min(span, speech_dur))
        start_sec, end_sec = time_bounds(speech_dur, "absolute", span, span, rng, self.safety_min)
        start_idx, end_idx = int(start_sec * sr), int(end_sec * sr)
        # start and end are rounded to 1 ms, so the end can overshoot the clip by a few samples: clamp it
        # (only those clips are affected).
        end_idx = min(end_idx, int(round(speech_dur * sr)))
        slice_len = min(end_idx - start_idx, n_len)
        n_start = rng.randint(0, max(0, n_len - slice_len))
        offset = t0 + n_start
        if self.retrim_slice and slice_len > 0:
            piece = noise[offset : offset + slice_len]
            lead, stop = active_span(self.dsp.active_frames(piece, sr, self.trim_rel_db, self.frame), slice_len, sr, self.frame)
            if stop - lead >= int(self.safety_min * sr):
                offset, slice_len = offset + lead, stop - lead
                start_sec = round(start_sec + lead / sr, 3)
                start_idx = int(start_sec * sr)
        return Span(start_sec, (start_idx + slice_len) / sr, offset, slice_len)

    def accept(self, noise_slice: np.ndarray, sr: int) -> bool:
        """Whether the chosen slice is audible enough (``min_active_ratio``)."""
        if self.min_active_ratio <= 0.0:
            return True
        mask = self.dsp.active_frames(noise_slice, sr, self.trim_rel_db, self.frame)
        return active_ratio(mask) >= self.min_active_ratio
