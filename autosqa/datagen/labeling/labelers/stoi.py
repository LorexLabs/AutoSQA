"""STOI (short-time objective intelligibility, ``pystoi``) of the degraded clip against its clean reference.

What is computed, exactly as the original labeling script did:

* both files are decoded to float64 at their **native** sample rates
  (:func:`autosqa.core.audio.load_pair`), multichannel audio is averaged to mono;
* the two rates must be equal. A pair whose rates differ is a per-clip failure with the two rates in the reason
  (counted and gated by ``max_error_rate``, whose default 0 stops the run);
* the longer signal is truncated to the length of the shorter one;
* ``pystoi.stoi(clean, degraded, sample_rate, extended=False)`` -- pystoi
  resamples to its internal 10 kHz itself -- and the raw float is stored.
  Rounding is the dimension's business (``store_decimals``).

A clean clip (the injector re-encodes the clean file when the cell is
``clean``) simply scores about 1.0; there is no special case.

Parameters (``labelers.<id>``)
    ``extended`` (false)
        Extended STOI (``pystoi``'s ``extended=True``).
    ``sample_rate`` (null)
        ``null`` keeps the behaviour above. An integer resamples **both** files
        to that rate (soxr) before scoring: use it when your clean corpus is
        not stored at the run's sample rate, so that the two native rates differ.
    ``workers`` (1), ``chunksize`` (8)
        The process pool of :class:`~autosqa.datagen.labeling.base.PerClipLabeler`.

``backend`` (constructor argument) replaces ``pystoi.stoi`` in unit tests: a
picklable callable ``(clean, degraded, sample_rate, extended=...) -> float``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import numpy as np

from autosqa.core.audio import load_pair, probe
from autosqa.core.config import ConfigError
from autosqa.core.errors import ContractError
from autosqa.core.registry import LABELERS
from autosqa.core.rundir import RunDir
from autosqa.datagen.labeling.base import ClipFailure, ClipRef, PerClipLabeler

__all__ = ["StoiLabeler"]

Backend = Callable[..., float]


@LABELERS.register("stoi")
class StoiLabeler(PerClipLabeler):
    """See the module docstring. Provides ``stoi`` (scalar, 0-1)."""

    name = "stoi"
    impl_version = 1
    requires = frozenset({"audio:degraded", "audio:clean"})
    provides: ClassVar[dict[str, str]] = {"stoi": "scalar"}
    config_keys = frozenset({"extended", "sample_rate"})

    def __init__(self, run: RunDir, *, backend: Backend | None = None, **kwargs: Any):
        super().__init__(run, **kwargs)
        self.backend: Backend | None = backend
        source = str(run.run_yaml)
        extended = self.params.get("extended", False)
        if not isinstance(extended, bool):
            raise ConfigError(f"extended must be true or false, got {extended!r}", path=f"{self.config_section}.extended", source=source)
        self.extended: bool = extended
        rate = self.params.get("sample_rate")
        if rate is not None and (isinstance(rate, bool) or not isinstance(rate, int) or rate < 1):
            raise ConfigError(
                f"sample_rate must be null (score at the files' native rate) or a positive integer, got {rate!r}",
                path=f"{self.config_section}.sample_rate",
                source=source,
            )
        self.sample_rate: int | None = rate

    def worker_setup(self) -> None:
        if self.backend is None:
            try:
                from pystoi import stoi
            except ImportError as exc:
                raise ContractError(f"the stoi labeler needs pystoi (pip install 'autosqa[datagen]'): {exc}") from exc
            self.backend = stoi

    def extra_summary(self) -> list[tuple[str, Any]]:
        rate = "native (clean and degraded must agree)" if self.sample_rate is None else f"both resampled to {self.sample_rate} Hz"
        return [("extended", self.extended), ("sample rate", rate), ("workers", self.workers)]

    def label_one(self, clip: ClipRef) -> Mapping[str, Any]:
        assert self.backend is not None, "worker_setup() was not called"
        if clip.clean is None:
            raise ContractError(f"clip '{clip.file_id}': no clean reference path")
        if self.sample_rate is None:  # only pairs whose native rates agree are scored
            sr_clean, sr_degraded = probe(clip.clean).sample_rate, probe(clip.degraded).sample_rate
            if sr_clean != sr_degraded:
                raise ClipFailure(
                    f"sample rates differ: clean {sr_clean} Hz, degraded {sr_degraded} Hz "
                    f"(set {self.config_section}.sample_rate to resample both)"
                )
        clean, degraded, sr = load_pair(clip, sr=self.sample_rate, dtype=np.float64)  # mono, truncated to the shorter
        if len(clean) == 0:
            raise ClipFailure("empty audio")
        score = float(self.backend(clean, degraded, sr, extended=self.extended))
        if not math.isfinite(score):
            return self.failure(f"pystoi returned {score}")
        return {"stoi": score}
