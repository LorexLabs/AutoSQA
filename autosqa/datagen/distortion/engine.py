"""What happens to one clip: the settings read from ``run.yaml`` and the per-clip :class:`InjectEngine`.

The engine is plain Python on plain data (no run directory, no step
machinery), so that it can be rebuilt inside a worker process from the
picklable :class:`InjectSettings`, and used from a notebook or a test.

The per-clip random stream
--------------------------
For every clip the engine seeds the generator behind the global :mod:`random`
module with ``f"{seed}:{file_id}"`` and consumes draws in a fixed order:

1. one ``random()``: the cell (clean / noise only / distortion only / both);
   :func:`autosqa.core.ids.decide_cells` performs the same draw, which is how
   the sampling plan knows the noisy clips without running the injection;
2. when the clip receives noise: the placement's draws, then one ``uniform``
   for the SNR;
3. when the clip receives a distortion: no draw for the subtype -- the one with
   the largest ``sha1(f"{seed}:{file_id}:{name}")`` wins (rendezvous hashing),
   so adding or removing a subtype only moves the clips of that subtype; then
   two ``uniform`` draws for the span (none for a whole-clip span), then
   whatever the distortion itself draws from ``ctx.rng``.

Libraries that draw from the global ``random`` module (audiomentations) take part
in the same stream, because ``ctx.rng`` *is* the global generator. ``numpy.random``
is seeded per clip (from ``sha1(f"{seed}:{file_id}:numpy")``) right before a
distortion runs. The global state of both generators is restored after the clip.
A placement that is re-drawn (``accept`` returned ``False``) draws from the
separate stream ``random.Random(f"{seed}:{file_id}:placement")``.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from autosqa.core.audio import audio_hash, write_flac_atomic
from autosqa.core.config import MISSING, RunConfig, get_path
from autosqa.core.errors import ConfigError, ContractError
from autosqa.core.ids import decide_cells
from autosqa.datagen.distortion.base import (
    GLOBAL_RNG,
    Distortion,
    DistortionContext,
    Span,
    build_distortions,
    build_placement,
    jsonable,
    time_bounds,
)
from autosqa.datagen.distortion.mixing import NumpyDSP, load_float32, mix_at_snr, peak_normalise
from autosqa.datagen.noise_prep.config import check_unknown_keys, require_key, require_ratios

__all__ = [
    "CELL_KEYS",
    "DROPPED_UNPLACEABLE",
    "InjectEngine",
    "InjectSettings",
    "cell_of",
    "numpy_seed",
    "read_settings",
    "rendezvous_pick",
    "speech_split_config",
]

CELL_KEYS = ("clean", "noise_only", "distortion_only", "noise_and_distortion")
#: The one value of a record's ``dropped`` list: planned noise the placement rejected every attempt for.
DROPPED_UNPLACEABLE = "noise:unplaceable"


@dataclass(frozen=True)
class InjectSettings:
    """Everything the engine needs, as plain picklable data (see :func:`read_settings`)."""

    seed: int
    sample_rate: int
    cells: dict[str, float]
    clip_id_prefix: str
    split_ratios: tuple[float, ...] = (0.90, 0.05, 0.05)
    split_seed: int = 42
    snr_db: tuple[float, float] | None = None
    snr_gate_rel_db: float | None = None
    placement: dict[str, Any] | None = None
    max_unplaceable: float = 0.0
    subtypes: list[Any] = field(default_factory=list)

    @property
    def noise_enabled(self) -> bool:
        return self.cells["noise_only"] + self.cells["noise_and_distortion"] > 0

    @property
    def distortion_enabled(self) -> bool:
        return self.cells["distortion_only"] + self.cells["noise_and_distortion"] > 0


def _number(mapping: Mapping[str, Any], key: str, where: str) -> float:
    return float(require_key(mapping, key, where=where, type_=(int, float)))


def speech_split_config(config: RunConfig) -> tuple[tuple[float, ...], int]:
    """``(ratios, seed)`` of the top-level ``speech_split`` section, read alike by ``noise.plan`` and ``inject``.

    The section is required whenever speech clips are split (every run: the
    split is a record field), so a distortion-only run declares it too, and
    nothing else of ``noise_prep``. A ``speech_split`` left under
    ``noise_prep.plan`` (its earlier place) is refused, never read.
    """
    if get_path(config.raw, "noise_prep.plan.speech_split") is not MISSING:
        raise ConfigError(
            "speech_split is a top-level section now (`speech_split: {ratios, seed}` next to `cells`); move it out of noise_prep.plan",
            path="noise_prep.plan.speech_split",
            source=config.source,
        )
    split = config.section("speech_split")
    if not split:
        raise ConfigError("missing required section {ratios, seed}", path="speech_split", source=config.source)
    check_unknown_keys(split, ("ratios", "seed"), where="speech_split")
    return require_ratios(split, where="speech_split"), require_key(split, "seed", where="speech_split", type_=int)


def read_settings(config: RunConfig) -> InjectSettings:
    """Parse ``cells``, ``noise``, ``distortion``, ``clip_id_prefix`` and the speech split.

    Every key the computation needs is required; a missing or mistyped one
    raises :class:`ConfigError` with its dotted path. The ``noise`` section is
    only read when the cells give noise a non-zero share, the ``distortion``
    section only when they give distortion one.
    """
    cells_raw = config.section("cells")
    if not cells_raw:
        raise ConfigError("missing required section", path="cells", source=config.source)
    check_unknown_keys(cells_raw, CELL_KEYS, where="cells")
    cells = {k: _number(cells_raw, k, "cells") for k in CELL_KEYS}
    if any(v < 0 or v > 1 for v in cells.values()) or abs(sum(cells.values()) - 1.0) > 1e-9:
        raise ConfigError(f"the four cells must lie in [0, 1] and sum to 1, got {cells} (sum {sum(cells.values())})", path="cells")

    prefix = config.require("clip_id_prefix", str)
    check_unknown_keys(config.section("inject"), ("verify",), where="inject")

    ratios, split_seed = speech_split_config(config)

    settings: dict[str, Any] = {}
    noisy = cells["noise_only"] + cells["noise_and_distortion"] > 0
    distorting = cells["distortion_only"] + cells["noise_and_distortion"] > 0
    if noisy:
        noise = config.section("noise")
        if not noise:
            raise ConfigError("missing required section (the cells give noise a non-zero share)", path="noise", source=config.source)
        check_unknown_keys(noise, ("snr_db", "snr_gate_rel_db", "placement", "max_unplaceable"), where="noise")
        snr = require_key(noise, "snr_db", where="noise", type_=list)
        if len(snr) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in snr) or snr[0] > snr[1]:
            raise ConfigError(f"expected [lo, hi] in dB with lo <= hi, got {snr!r}", path="noise.snr_db")
        gate = _number(noise, "snr_gate_rel_db", "noise")
        if gate > 0:
            raise ConfigError(f"must be <= 0 (dB under the loudest frame), got {gate}", path="noise.snr_gate_rel_db")
        placement = require_key(noise, "placement", where="noise", type_=dict)
        limit = noise.get("max_unplaceable", 0.0)
        if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0.0 <= limit <= 1.0:
            raise ConfigError(f"expected a fraction in [0, 1], got {limit!r}", path="noise.max_unplaceable")
        settings.update(
            snr_db=(float(snr[0]), float(snr[1])),
            snr_gate_rel_db=gate,
            placement=dict(placement),
            max_unplaceable=float(limit),
        )
    if distorting:
        dist = config.section("distortion")
        if not dist:
            raise ConfigError(
                "missing required section (the cells give distortion a non-zero share)", path="distortion", source=config.source
            )
        check_unknown_keys(dist, ("subtypes",), where="distortion")
        subtypes = require_key(dist, "subtypes", where="distortion", type_=list)
        settings.update(subtypes=list(subtypes))
    return InjectSettings(
        seed=config.seed,
        sample_rate=config.sample_rate,
        cells=cells,
        clip_id_prefix=prefix,
        split_ratios=ratios,
        split_seed=split_seed,
        **settings,
    )


# -- small pure helpers --------------------------------------------------------------------


def numpy_seed(seed: int, file_id: str) -> int:
    """The per-clip seed of ``numpy.random`` (32 bits of ``sha1(f"{seed}:{file_id}:numpy")``)."""
    return int.from_bytes(hashlib.sha1(f"{seed}:{file_id}:numpy".encode()).digest()[:4], "big")


def rendezvous_pick(names: list[str], seed: int, file_id: str) -> int:
    """Index of the name with the largest ``sha1(f"{seed}:{file_id}:{name}")`` (highest-random-weight hashing)."""
    scores = [hashlib.sha1(f"{seed}:{file_id}:{name}".encode()).hexdigest() for name in names]
    return max(range(len(names)), key=lambda i: (scores[i], names[i]))


def cell_of(events: list[dict]) -> str:
    """The cell a clip is in, from what was actually injected."""
    noise = any(e.get("type") == "Noise" for e in events)
    dist = any(e.get("type") == "Distortion" for e in events)
    if noise and dist:
        return "noise_and_distortion"
    if noise:
        return "noise_only"
    return "distortion_only" if dist else "clean"


# -- the engine ------------------------------------------------------------------------------


class InjectEngine:
    """Mix, distort and write one clip at a time. Build once per process, then :meth:`setup`, then :meth:`inject`."""

    def __init__(self, settings: InjectSettings):
        self.settings = settings
        self.dsp = NumpyDSP()
        self.placement = build_placement(settings.placement, "noise.placement") if settings.noise_enabled else None
        self.distortions: list[Distortion] = (
            build_distortions(settings.subtypes, "distortion.subtypes") if settings.distortion_enabled else []
        )
        self.names = [d.name for d in self.distortions]

    def setup(self) -> None:
        """Load every backend; a missing optional library raises here, before any clip is touched."""
        self.dsp.setup()
        hook = getattr(self.placement, "setup", None)
        if callable(hook):
            hook(self.dsp)
        for dist in self.distortions:
            dist.setup()

    # -- one clip ------------------------------------------------------------------------

    def inject(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """Process one clip. ``task``: ``file_id``, ``audio`` (clean file), ``out`` (FLAC to write), ``noise``.

        ``noise`` is ``None`` or ``{"path": <file>, "event": {label, category, ...}}``.
        Returns ``{"events", "audio_hash", "dropped", "n_channels", "resampled"}``.
        """
        saved = random.getstate()
        try:
            return self._inject(task)
        finally:
            random.setstate(saved)

    def _inject(self, task: Mapping[str, Any]) -> dict[str, Any]:
        s = self.settings
        file_id = task["file_id"]
        add_noise, add_dist = decide_cells(file_id, s.seed, s.cells)
        rng = GLOBAL_RNG
        rng.seed(f"{s.seed}:{file_id}")
        rng.random()  # the cell draw (decide_cells made the same one)

        dropped: list[str] = []
        if add_noise and task.get("noise") is None:
            # The frozen plan is authoritative and complete: the step refuses such a clip before any task is built.
            raise ContractError(f"clip '{file_id}': the cell draw gives it noise, but the task carries no plan row")

        raw, native_sr = load_float32(task["audio"])
        wav = self.dsp.resample(self.dsp.downmix(raw), native_sr, s.sample_rate)
        wav = np.array(wav, dtype=np.float32, copy=True)
        if wav.size == 0:
            raise ContractError(f"clip '{file_id}': the clean audio is empty ({task['audio']})")
        dur = wav.size / s.sample_rate

        events: list[dict] = []
        if add_noise:
            event = self._add_noise(wav, dur, task["noise"], file_id, rng)
            if event is None:
                dropped.append(DROPPED_UNPLACEABLE)
            else:
                events.append(event)
        if add_dist:
            events.append(self._add_distortion(wav, dur, file_id, rng))

        wav = peak_normalise(wav)
        pcm = write_flac_atomic(task["out"], wav, s.sample_rate)
        return {
            "events": events,
            "audio_hash": audio_hash(pcm, s.sample_rate),
            "dropped": dropped,
            "n_channels": int(raw.shape[0]),
            "resampled": int(native_sr) != int(s.sample_rate),
        }

    # -- noise -------------------------------------------------------------------------------

    def load_noise(self, path: str | Path) -> np.ndarray:
        """The noise clip as mono float32 at the run's sample rate (channel mean first, then resampling)."""
        raw, native_sr = load_float32(path)
        return self.dsp.resample(self.dsp.downmix(raw), native_sr, self.settings.sample_rate)

    def _checked_span(self, span: Any, n_noise: int, n_speech: int) -> tuple[int, int]:
        sr = self.settings.sample_rate
        who = f"placement {type(self.placement).__qualname__}"
        if not isinstance(span, Span):
            raise ContractError(f"{who}.place() must return a Span, got {type(span).__name__}")
        ints = all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in (span.src_offset, span.src_len))
        if not ints or span.src_len <= 0 or span.src_offset < 0 or span.src_offset + span.src_len > n_noise:
            raise ContractError(
                f"{who}: slice [{span.src_offset}, +{span.src_len}) does not lie inside the {n_noise}-sample noise clip"
            )
        start_idx = int(span.start_sec * sr)
        end_idx = start_idx + int(span.src_len)
        if start_idx < 0 or end_idx > n_speech:
            raise ContractError(
                f"{who}: samples [{start_idx}, {end_idx}) do not lie inside the {n_speech}-sample speech clip "
                "(clamp the slice length to the clip)"
            )
        if abs(span.end_sec - end_idx / sr) > 1e-3 + 1.0 / sr:
            raise ContractError(
                f"{who}: end_sec {span.end_sec} does not match start_sec + src_len / sr = {end_idx / sr:.4f}"
            )
        return start_idx, end_idx

    def _add_noise(self, wav: np.ndarray, dur: float, noise: Mapping[str, Any], file_id: str, rng: random.Random) -> dict | None:
        s = self.settings
        sr = s.sample_rate
        assert self.placement is not None and s.snr_db is not None and s.snr_gate_rel_db is not None
        n_wav = self.load_noise(noise["path"])
        if n_wav.size == 0:
            raise ContractError(f"noise clip '{noise['event'].get('noise_clip_id')}' is empty ({noise['path']})")

        span = self.placement.place(dur, n_wav, sr, rng)
        snr_db = round(rng.uniform(s.snr_db[0], s.snr_db[1]), 2)

        start_idx, end_idx = self._checked_span(span, n_wav.size, wav.size)
        accept = getattr(self.placement, "accept", None)
        if callable(accept) and not accept(n_wav[span.src_offset : span.src_offset + span.src_len], sr):
            sub = random.Random(f"{s.seed}:{file_id}:placement")
            for _ in range(int(getattr(self.placement, "max_redraws", 0))):
                span = self.placement.place(dur, n_wav, sr, sub)
                start_idx, end_idx = self._checked_span(span, n_wav.size, wav.size)
                if accept(n_wav[span.src_offset : span.src_offset + span.src_len], sr):
                    break
            else:
                return None

        piece = n_wav[span.src_offset : span.src_offset + span.src_len]
        mixed = mix_at_snr(wav[start_idx:end_idx], piece, snr_db, sr, s.snr_gate_rel_db, self.dsp)
        if mixed is None:
            raise ContractError(
                f"clip '{file_id}': cannot scale noise clip '{noise['event'].get('noise_clip_id')}' to an SNR: the "
                "speech segment or the noise slice is digital silence"
            )
        wav[start_idx:end_idx] = mixed
        return {
            "type": "Noise",
            "start": float(span.start_sec),  # the placement's value (time_bounds rounds to 3 dp)
            "end": end_idx / sr,  # sample-exact; rounding happens only where a line is printed
            "snr": snr_db,
            **noise["event"],
            "src_start": round(int(span.src_offset) / sr, 4),
            "src_dur": round(int(span.src_len) / sr, 4),
        }

    # -- distortion ----------------------------------------------------------------------------

    def pick_distortion(self, file_id: str) -> Distortion:
        return self.distortions[rendezvous_pick(self.names, self.settings.seed, file_id)]

    def _add_distortion(self, wav: np.ndarray, dur: float, file_id: str, rng: random.Random) -> dict:
        s = self.settings
        sr = s.sample_rate
        dist = self.pick_distortion(file_id)
        if dist.span is None:
            d_start, d_end = 0.0, dur
        else:
            d_start, d_end = time_bounds(dur, "ratio", dist.span[0], dist.span[1], rng)
        lo, hi = int(d_start * sr), min(int(d_end * sr), wav.size)
        if hi <= lo:
            raise ContractError(f"clip '{file_id}': empty span [{d_start}, {d_end}] s for distortion '{dist.name}'")
        seg = wav[lo:hi].copy()
        view = wav.view()
        view.flags.writeable = False
        ctx = DistortionContext(file_id=file_id, sr=sr, clip=view, start=lo, end=hi, rng=rng)
        np_state = np.random.get_state()
        np.random.seed(numpy_seed(s.seed, file_id))
        try:
            result = dist.apply(seg, ctx)
        finally:
            np.random.set_state(np_state)
        if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[1], Mapping):
            raise ContractError(f"distortion '{dist.name}': apply() must return (samples, params dict)")
        out = np.asarray(result[0], dtype=np.float32)
        if out.ndim != 1 or out.size == 0 or not np.isfinite(out).all():
            raise ContractError(
                f"clip '{file_id}': distortion '{dist.name}' returned samples of shape {out.shape} "
                "(expected non-empty mono) or non-finite values"
            )
        if dist.length == "preserve" and out.size != hi - lo:
            raise ContractError(
                f"clip '{file_id}': distortion '{dist.name}' returned {out.size} samples for a {hi - lo}-sample span; "
                "set length = 'pad_or_trim' on the class or use match_length()"
            )
        n = min(out.size, hi - lo)
        wav[lo : lo + n] = out[:n]
        return {
            "type": "Distortion",
            "start": float(d_start),  # both 3 dp from time_bounds
            "end": float(d_end),
            "label": dist.name,
            "params": jsonable(dict(result[1])),
        }
