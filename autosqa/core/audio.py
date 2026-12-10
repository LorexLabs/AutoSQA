"""Audio I/O shared by the labelers, the STOI path and the run verifier: soundfile + soxr only.

One convention for every audio read *outside* the injector:

``mono``
    Channel **mean** (``wav.mean(dim=0)`` on float32 for the scorers,
    ``c.mean(axis=1)`` on float64 for the STOI labeler), as the noise loader of
    the injector does. Every corpus of the released AutoSQA-1k data is mono, so
    the down-mix rule never changed one of its values.
``resampling``
    ``soxr`` at ``HQ`` quality, applied only when a target rate is asked for and
    differs from the file's rate. One path deliberately keeps ``torchaudio``'s sinc
    resampler instead, because its outputs are compared sample by sample with
    the released data: the DistillMOS labeler (the loader the released scores were made with). It imports
    ``torchaudio`` lazily in its own module; nothing here imports torch.
``dtype``
    Files are decoded by libsndfile directly into the requested dtype. For 16-bit
    sources ``float32`` and ``float64`` decode to the same values (``x / 32768``
    is exact in both), so a float32 read equals ``float64 -> astype(float32)``.
``FLAC``
    Always ``PCM_16``. :func:`float_to_int16` reproduces libsndfile's own
    float-to-16-bit conversion for FLAC (``lrint(x * 32768)`` computed in the
    array's precision, clipped to the int16 range), so the PCM that
    :func:`write_flac_atomic` returns is exactly what the file holds, and
    :func:`audio_hash` of it equals :func:`audio_hash_file` of the written file.

Every failure to probe, decode or write a file raises :class:`AudioError` (a
:class:`~autosqa.core.errors.ContractError`) naming the file; nothing returns a
placeholder.
"""

from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soundfile as sf

from autosqa.core.errors import ContractError
from autosqa.core.io import fsync_dir

__all__ = [
    "AudioError",
    "AudioInfo",
    "ClipPaths",
    "audio_hash",
    "audio_hash_file",
    "float_to_int16",
    "load_audio",
    "load_pair",
    "probe",
    "write_flac_atomic",
]

#: Resampler quality passed to ``soxr.resample``.
SOXR_QUALITY = "HQ"
#: Digest length (bytes) of :func:`audio_hash`; 16 bytes = 32 hex characters, like the record hashes.
_DIGEST_SIZE = 16
_FLOAT_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
_INT16 = np.dtype(np.int16)
_PCM_SCALE = 32768.0


class AudioError(ContractError):
    """An audio file cannot be probed, decoded or written. The message names the file."""


@dataclass(frozen=True)
class AudioInfo:
    """Header information of an audio file (no samples are decoded)."""

    path: str
    duration: float
    sample_rate: int
    channels: int
    subtype: str
    frames: int


class ClipPaths(Protocol):
    """What :func:`load_pair` needs of a clip reference: the two paths and an id for messages."""

    @property
    def file_id(self) -> str: ...

    @property
    def degraded(self) -> Path: ...

    @property
    def clean(self) -> Path | None: ...


def _check_exists(path: str | os.PathLike[str]) -> Path:
    file = Path(path)
    if not file.is_file():
        raise AudioError(f"audio file not found: {file}")
    return file


def probe(path: str | os.PathLike[str]) -> AudioInfo:
    """Read the header of ``path`` (duration, rate, channels, subtype); raises :class:`AudioError`."""
    file = _check_exists(path)
    try:
        info = sf.info(str(file))
    except (OSError, RuntimeError, ValueError) as exc:
        raise AudioError(f"cannot probe audio file {file}: {exc}") from exc
    return AudioInfo(
        path=str(file),
        duration=float(info.duration),
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        subtype=str(info.subtype),
        frames=int(info.frames),
    )


def _as_dtype(dtype: Any) -> np.dtype:
    dt = np.dtype(dtype)
    if dt not in _FLOAT_DTYPES and dt != _INT16:
        raise ValueError(f"unsupported audio dtype {dt}: use float32, float64 or int16")
    return dt


def load_audio(
    path: str | os.PathLike[str],
    *,
    sr: int | None = None,
    mono: bool = True,
    dtype: Any = np.float32,
) -> tuple[np.ndarray, int]:
    """Decode ``path`` and return ``(samples, sample_rate)``.

    ``samples`` has shape ``[T]`` when mono (the channel mean of a multichannel
    file) and ``[C, T]`` otherwise. With ``sr`` given, the audio is resampled with
    soxr ``HQ`` when the file's rate differs, and ``sr`` is returned; ``None``
    returns the file's own rate. ``dtype`` is float32, float64 or int16; int16
    cannot be resampled and cannot be averaged to mono (both raise), so it is
    only for reading a 16-bit file as is.
    """
    file = _check_exists(path)
    dt = _as_dtype(dtype)
    try:
        data, native_sr = sf.read(str(file), dtype=dt.name, always_2d=True)  # (T, C)
    except (OSError, RuntimeError, ValueError) as exc:
        raise AudioError(f"cannot decode audio file {file}: {exc}") from exc
    native_sr = int(native_sr)
    if mono and data.shape[1] > 1:
        if dt == _INT16:
            raise AudioError(f"{file}: cannot average {data.shape[1]} channels to mono as int16; read as float")
        data = data.mean(axis=1, dtype=dt, keepdims=True)
    out_sr = native_sr
    if sr is not None and int(sr) != native_sr:
        if dt == _INT16:
            raise AudioError(f"{file}: cannot resample int16 samples ({native_sr} -> {sr} Hz); read as float")
        import soxr  # resampling only; kept out of the import-time footprint of the package

        data = soxr.resample(data, native_sr, int(sr), quality=SOXR_QUALITY)
        data = np.asarray(data, dtype=dt)
        if data.ndim == 1:
            data = data[:, None]
        out_sr = int(sr)
    if data.shape[1] == 1:
        return np.ascontiguousarray(data[:, 0]), out_sr
    return np.ascontiguousarray(data.T), out_sr


def load_pair(
    ref: ClipPaths,
    *,
    sr: int | None = None,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Load the clean and degraded audio of one clip as mono arrays of a common length.

    Both files are decoded with :func:`load_audio`. Without ``sr`` their native
    sample rates must be equal (:class:`~autosqa.core.errors.ContractError`
    otherwise); with ``sr`` both are resampled to it. The longer signal is
    truncated to the shorter one. Returns ``(clean, degraded, sample_rate)``.
    """
    file_id = getattr(ref, "file_id", "?")
    if ref.clean is None:
        raise ContractError(f"clip '{file_id}': load_pair needs a clean reference path, got None")
    clean, sr_clean = load_audio(ref.clean, sr=sr, mono=True, dtype=dtype)
    degraded, sr_degraded = load_audio(ref.degraded, sr=sr, mono=True, dtype=dtype)
    if sr_clean != sr_degraded:
        raise ContractError(
            f"clip '{file_id}': sample rates differ: clean {sr_clean} Hz ({ref.clean}) vs "
            f"degraded {sr_degraded} Hz ({ref.degraded}); pass sr= to resample both"
        )
    n = min(len(clean), len(degraded))
    return clean[:n], degraded[:n], sr_clean


def float_to_int16(wav: np.ndarray) -> np.ndarray:
    """libsndfile's float -> 16-bit conversion for FLAC, in numpy.

    ``lrint(x * 32768)`` computed in the array's own precision (float32 stays
    float32, exactly as ``sf.write`` of a float32 array does), rounded half to
    even, clipped to ``[-32768, 32767]``. An int16 array is returned unchanged.

    This is libsndfile's *FLAC* rule, the only container the pipeline writes.
    Its WAV writer scales floats by 32767 instead, so a float array written to
    ``.wav`` does not round the same way; hash WAV files only from int16 data.
    """
    arr = np.asarray(wav)
    if arr.dtype == _INT16:
        return arr
    if arr.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"float_to_int16 expects float32/float64/int16 samples, got {arr.dtype}")
    scaled = arr * arr.dtype.type(_PCM_SCALE)
    return np.clip(np.rint(scaled), -32768, 32767).astype(np.int16)


def write_flac_atomic(
    path: str | os.PathLike[str],
    wav: np.ndarray,
    sr: int,
    subtype: str = "PCM_16",
) -> np.ndarray:
    """Write ``wav`` (``[T]`` or ``[C, T]``, float or int16) as a FLAC file atomically.

    The samples are converted with :func:`float_to_int16`, written to
    ``<path>.tmp.<pid>`` in the same directory, fsynced and renamed over
    ``path``. Returns the int16 PCM that was written (same layout as ``wav``),
    which is what :func:`audio_hash` should be computed on. Only ``PCM_16`` is
    supported: the audio hash is defined on 16-bit PCM.
    """
    if subtype != "PCM_16":
        raise ValueError(f"write_flac_atomic writes PCM_16 only (audio_hash is defined on 16-bit PCM), got {subtype!r}")
    if int(sr) <= 0:
        raise ValueError(f"sample rate must be positive, got {sr}")
    pcm = float_to_int16(wav)
    if pcm.ndim == 1:
        frames = pcm
    elif pcm.ndim == 2:
        frames = np.ascontiguousarray(pcm.T)  # [C, T] -> (T, C) for libsndfile
    else:
        raise ValueError(f"expected samples of shape [T] or [C, T], got {pcm.shape}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        sf.write(str(tmp), frames, int(sr), subtype=subtype, format="FLAC")
        fd = os.open(tmp, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    fsync_dir(target.parent)
    return pcm


def audio_hash(pcm: np.ndarray, sr: int) -> str:
    """Content hash of 16-bit PCM: BLAKE2b over the sample rate and the raw little-endian int16 bytes.

    ``pcm`` is ``[T]`` (mono) or ``[C, T]``; multichannel audio is hashed in
    interleaved file order. The header is ``struct.pack("<IH", sr, channels)``
    (fixed width, so a rate can never alias sample bytes). Only int16 input is
    accepted: hashing floats would silently depend on the caller's rounding.
    """
    arr = np.asarray(pcm)
    if arr.dtype != _INT16:
        raise ContractError(f"audio_hash takes int16 PCM (use float_to_int16 first), got {arr.dtype}")
    if arr.ndim == 1:
        channels, ordered = 1, arr
    elif arr.ndim == 2:
        channels, ordered = arr.shape[0], arr.T
    else:
        raise ContractError(f"audio_hash expects samples of shape [T] or [C, T], got {arr.shape}")
    digest = hashlib.blake2b(digest_size=_DIGEST_SIZE)
    digest.update(struct.pack("<IH", int(sr), int(channels)))
    digest.update(np.ascontiguousarray(ordered, dtype="<i2").tobytes())
    return digest.hexdigest()


def audio_hash_file(path: str | os.PathLike[str]) -> str:
    """:func:`audio_hash` of a 16-bit PCM file, decoded losslessly as int16.

    FLAC and WAV ``PCM_16`` files hash to the value the writer computed before
    writing. Any other subtype raises :class:`AudioError`: decoding it to int16
    would be lossy and the hash would not be the content hash of the file.
    """
    info = probe(path)
    if info.subtype != "PCM_16":
        raise AudioError(f"audio_hash_file needs a 16-bit PCM file, {info.path} is {info.subtype}")
    try:
        data, sr = sf.read(info.path, dtype="int16", always_2d=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise AudioError(f"cannot decode audio file {info.path}: {exc}") from exc
    pcm = data[:, 0] if data.shape[1] == 1 else data.T
    return audio_hash(pcm, int(sr))
