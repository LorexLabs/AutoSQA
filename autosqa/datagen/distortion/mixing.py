"""Level measurement and mixing: gated RMS, SNR scaling, content trimming, peak normalisation.

Definitions
-----------
*Frame level*: a signal is cut into consecutive ``frame``-second frames (10 ms by
default; a trailing partial frame is ignored); the level of a frame is
``sqrt(mean(x^2) + 1e-12)``. A frame is *active* when it lies no more than
``|rel_db|`` dB under the loudest frame: ``20 * log10(level / peak + 1e-12) >= rel_db``.

*Gated RMS* (in the spirit of ITU-R BS.1770 gating): the RMS over the active
frames only, ``sqrt(mean(level_active^2))``. A plain RMS averages the silence in,
so a mostly quiet noise clip would get a large gain and its few loud moments
would land far above the nominal SNR. A signal shorter than three frames falls
back to the plain RMS.

*SNR scaling*: the noise slice is multiplied by ``(gated_rms(speech segment) /
10^(snr_db / 20)) / gated_rms(noise slice)``; both levels are measured on exactly
the samples that are mixed.

*Content bounds* (``trim_to_content``): the sample range from the first to the
last active frame of a clip, widened by ``pad`` seconds on either side; the
whole clip when it has fewer than three frames or the range would be shorter
than ``safety_min`` seconds.

*Peak normalisation*: a signal whose absolute peak exceeds 1.0 is divided by
that peak; anything else is left untouched.

Arithmetic
----------
:class:`NumpyDSP` accumulates levels in float64 and resamples with soxr ``HQ``.
It needs nothing beyond numpy (and soxr when a file has to be resampled).

Everything here works on mono float32 numpy arrays of shape ``[T]``.
"""

from __future__ import annotations

import math
import os

import numpy as np
import soundfile as sf

from autosqa.core.audio import AudioError
from autosqa.datagen.distortion.base import require_backend

__all__ = [
    "DEFAULT_FRAME",
    "NumpyDSP",
    "active_ratio",
    "active_span",
    "load_float32",
    "mix_at_snr",
    "peak_normalise",
]

#: Frame length (seconds) of every level measurement.
DEFAULT_FRAME = 0.010
_EPS = 1e-12


def _frame_count(n: int, sr: int, frame: float) -> tuple[int, int]:
    f = max(1, int(frame * sr))
    return f, n // f


class NumpyDSP:
    """Float64 level measurement + soxr resampling; see the module docstring."""

    def setup(self) -> None:
        """Nothing to load."""

    def check_resampler(self) -> None:
        require_backend("soxr", needed_by="resampling audio to the run's sample rate")

    # -- loading helpers -----------------------------------------------------------

    def downmix(self, wav: np.ndarray) -> np.ndarray:
        """``[C, T]`` -> ``[T]`` by channel mean."""
        if wav.ndim == 1:
            return wav
        if wav.shape[0] == 1:
            return np.ascontiguousarray(wav[0])
        return wav.mean(axis=0, dtype=np.float32)

    def resample(self, wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
        if int(sr_in) == int(sr_out):
            return wav
        soxr = require_backend("soxr", needed_by="resampling audio to the run's sample rate")
        return np.ascontiguousarray(soxr.resample(wav, int(sr_in), int(sr_out), quality="HQ"), dtype=np.float32)

    # -- levels --------------------------------------------------------------------

    def frame_levels_db(self, x: np.ndarray, sr: int, frame: float = DEFAULT_FRAME) -> tuple[np.ndarray, np.ndarray] | None:
        """``(levels, levels in dB relative to the loudest frame)``; ``None`` for fewer than three frames."""
        f, nf = _frame_count(x.size, sr, frame)
        if nf < 3:
            return None
        frames = np.asarray(x[: nf * f], dtype=np.float64).reshape(nf, f)
        levels = np.sqrt(np.mean(frames**2, axis=1) + _EPS)
        peak = levels.max()
        return levels, 20.0 * np.log10(levels / peak + _EPS)

    def rms(self, x: np.ndarray) -> float:
        n = x.size
        return float(np.sqrt(np.sum(np.asarray(x, dtype=np.float64) ** 2)) / math.sqrt(max(1, n)))

    def gated_rms(self, x: np.ndarray, sr: int, rel_db: float = -40.0, frame: float = DEFAULT_FRAME) -> float:
        measured = self.frame_levels_db(x, sr, frame)
        if measured is None:
            return self.rms(x)
        levels, db = measured
        keep = levels[db >= rel_db]
        if keep.size == 0:
            return self.rms(x)
        return float(np.sqrt(np.mean(keep**2)))

    def scale_noise(
        self, speech: np.ndarray, noise: np.ndarray, snr_db: float, sr: int, gate_db: float, frame: float = DEFAULT_FRAME
    ) -> np.ndarray | None:
        """``noise`` scaled so that the gated-RMS SNR against ``speech`` is ``snr_db``; ``None`` if a level is zero."""
        speech_rms = self.gated_rms(speech, sr, gate_db, frame)
        noise_rms = self.gated_rms(noise, sr, gate_db, frame)
        if speech_rms == 0 or noise_rms == 0:
            return None
        gain = (speech_rms / (10 ** (snr_db / 20.0))) / noise_rms
        return (np.asarray(noise, dtype=np.float64) * gain).astype(np.float32)

    def content_bounds(
        self, x: np.ndarray, sr: int, rel_db: float, pad: float, frame: float = DEFAULT_FRAME, safety_min: float = 0.05
    ) -> tuple[int, int]:
        """``(lo, hi)`` sample indices of the clip's own content, ``pad`` seconds kept on either side."""
        n = int(x.size)
        f, nf = _frame_count(n, sr, frame)
        measured = self.frame_levels_db(x, sr, frame)
        if measured is None:
            return 0, n
        keep = np.flatnonzero(measured[1] >= rel_db)
        if keep.size == 0:
            return 0, n
        pad_f = int(round(pad / frame))
        lo = max(0, int(keep[0]) - pad_f) * f
        hi = min(nf, int(keep[-1]) + 1 + pad_f) * f
        return (lo, hi) if hi - lo >= int(safety_min * sr) else (0, n)

    def active_frames(self, x: np.ndarray, sr: int, rel_db: float, frame: float = DEFAULT_FRAME) -> np.ndarray | None:
        """Boolean mask of the active frames of ``x``; ``None`` for fewer than three frames.

        Activity is relative to the loudest frame of ``x`` itself; a signal of pure digital silence has no
        active frame (relative to itself every frame of it would be "the loudest").
        """
        measured = self.frame_levels_db(x, sr, frame)
        if measured is None:
            return None
        if not np.any(x):
            return np.zeros(measured[1].shape, dtype=bool)
        return np.asarray(measured[1] >= rel_db)


# -- helpers ---------------------------------------------------------------------------


def load_float32(path: str | os.PathLike[str]) -> tuple[np.ndarray, int]:
    """Decode ``path`` to float32 ``[C, T]`` and its sample rate; raises :class:`AudioError` naming the file.

    The file is decoded to float64 and then cast, exactly as the released data
    was produced (for integer PCM sources both routes give the same values).
    """
    if not os.path.isfile(path):
        raise AudioError(f"audio file not found: {os.fspath(path)}")
    try:
        data, sr = sf.read(os.fspath(path), always_2d=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise AudioError(f"cannot decode audio file {os.fspath(path)}: {exc}") from exc
    return np.ascontiguousarray(data.T.astype(np.float32)), int(sr)


def peak_normalise(x: np.ndarray) -> np.ndarray:
    """``x / max|x|`` when the peak exceeds 1.0, else ``x`` itself (float32 arithmetic)."""
    if x.size == 0:
        return x
    peak = np.max(np.abs(x))
    if peak > 1.0:
        return x / peak
    return x


def mix_at_snr(
    speech: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    sr: int,
    gate_db: float,
    dsp: NumpyDSP,
    frame: float = DEFAULT_FRAME,
) -> np.ndarray | None:
    """``speech + scaled noise``, peak-normalised; ``None`` when no gain exists (a level is exactly zero)."""
    if speech.shape != noise.shape:
        raise ValueError(f"speech segment {speech.shape} and noise slice {noise.shape} differ in length")
    scaled = dsp.scale_noise(speech, noise, snr_db, sr, gate_db, frame)
    if scaled is None:
        return None
    return peak_normalise(speech + scaled)


def active_span(mask: np.ndarray | None, n: int, sr: int, frame: float = DEFAULT_FRAME) -> tuple[int, int]:
    """Sample range from the first to the last active frame of an ``n``-sample signal (no padding).

    ``(0, n)`` when the mask is ``None`` (too short to measure) or empty. The partial frame after the last
    full one belongs to the last frame: when that one is active the span runs to the end of the signal.
    """
    if mask is None or not mask.any():
        return 0, n
    f = max(1, int(frame * sr))
    idx = np.flatnonzero(mask)
    last = int(idx[-1])
    return int(idx[0]) * f, n if last == mask.size - 1 else min(n, (last + 1) * f)


def active_ratio(mask: np.ndarray | None) -> float:
    """Share of active frames; ``1.0`` for a signal too short to measure."""
    if mask is None or mask.size == 0:
        return 1.0
    return float(np.count_nonzero(mask)) / float(mask.size)
