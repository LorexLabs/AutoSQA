"""DistillMOS (``distillmos`` package, ``ConvTransformerSQAModel``): one implementation, three batching modes.

The model pads or crops every clip of a batch to the length of the longest one
before scoring (``segmenting_in_forward``), so **a clip's score depends on the
other clips in its batch**. The mode therefore matters for reproduction:

``per_clip`` (package default)
    Every clip is scored alone: no padding influence, the score is a function
    of the clip only.
``fixed_batch_zero_pad``
    The batching the released AutoSQA-1k scores were made with: consecutive chunks
    of ``batch_size`` records in input order (a DataLoader over the pending
    records, ``shuffle=False``, no length sorting, the last chunk partial), each
    zero-padded to its longest clip; a clip whose file cannot be decoded drops
    out of its chunk and is recorded as a
    failure. The step's own batch size equals ``batch_size``, so chunking the
    pending records forms exactly these batches.
``sample_budget``
    Streaming batches: within each chunk of ``chunk`` records, clips
    are sorted by header length and batches grow while
    ``(count + 1) * longest <= max_batch_samples`` and ``count < max_count``.

Audio is 16 kHz mono float32, decoded through :func:`autosqa.core.audio.load_audio`
(channel mean, ``wav.mean(dim=0)``) and resampled with
``torchaudio.functional.resample`` when a file is not at 16 kHz -- the resampler
the released scores were made with, kept so that scores of resampled files stay
comparable; ``torchaudio`` is imported only then. The model is built as
``ConvTransformerSQAModel().to(device).eval()`` (CUDA when available unless a
device is given) and column 0 of its ``(batch, 1)`` output is the score.

``backend`` (constructor argument) replaces the torch model: any callable taking
a float32 array ``(batch, samples)`` and returning one float per row; unit
tests inject a recording fake so the batching is verified without torch.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from autosqa.core.audio import AudioError, load_audio, probe
from autosqa.core.config import ConfigError
from autosqa.core.errors import ContractError
from autosqa.core.registry import LABELERS
from autosqa.core.rundir import RunDir
from autosqa.datagen.labeling.base import ClipRef, Labeler

__all__ = ["BATCHING_MODES", "TARGET_SR", "DistillMOSLabeler", "TorchDistillMOSBackend", "zero_pad"]

TARGET_SR = 16000
BATCHING_MODES = ("per_clip", "fixed_batch_zero_pad", "sample_budget")
_MODE_KEYS = {
    "per_clip": frozenset({"chunk"}),
    "fixed_batch_zero_pad": frozenset({"batch_size"}),
    "sample_budget": frozenset({"chunk", "max_batch_samples", "max_count"}),
}
Backend = Callable[[np.ndarray], Sequence[float]]


def zero_pad(wavs: Sequence[np.ndarray]) -> np.ndarray:
    """Stack 1-D float32 clips into ``(n, longest)``, zero-padded at the end."""
    longest = max(len(w) for w in wavs)
    batch = np.zeros((len(wavs), longest), dtype=np.float32)
    for i, w in enumerate(wavs):
        batch[i, : len(w)] = w
    return batch


class TorchDistillMOSBackend:
    """The real model: ``distillmos.ConvTransformerSQAModel`` on ``device`` (auto: CUDA if available)."""

    def __init__(self, device: str | None = None):
        try:
            import torch
            from distillmos import ConvTransformerSQAModel
        except ImportError as exc:
            raise ContractError(
                f"the distillmos labeler needs torch, torchaudio and distillmos (pip install 'autosqa[datagen]'): {exc}"
            ) from exc
        self.torch = torch
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ConvTransformerSQAModel().to(self.device).eval()

    def __call__(self, batch: np.ndarray) -> list[float]:
        x = self.torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(self.device)
        with self.torch.no_grad():
            out = self.model(x)
        return [float(v) for v in out.detach().cpu().reshape(x.shape[0], -1)[:, 0].tolist()]


def _resample_torchaudio(wav: np.ndarray, sr: int, target: int) -> np.ndarray:
    try:
        import torch
        import torchaudio
    except ImportError as exc:
        raise ContractError(
            f"the distillmos labeler resamples {sr} -> {target} Hz with torchaudio (the resampler of the released scores), "
            f"which is not installed: {exc}"
        ) from exc
    return torchaudio.functional.resample(torch.from_numpy(wav), sr, target).numpy()


@LABELERS.register("distillmos")
class DistillMOSLabeler(Labeler):
    """See the module docstring. Provides ``distillmos`` (scalar, 1-5)."""

    name = "distillmos"
    impl_version = 1
    requires = frozenset({"audio:degraded"})
    provides: ClassVar[dict[str, str]] = {"distillmos": "scalar"}
    config_keys = frozenset({"batching", "batch_size", "chunk", "max_batch_samples", "max_count"})

    def __init__(self, run: RunDir, *, backend: Backend | None = None, **kwargs: Any):
        super().__init__(run, **kwargs)
        self.backend: Backend | None = backend
        self._n_model_batches = 0
        params = self.params
        source = str(run.run_yaml)
        mode = params.get("batching", "per_clip")
        if mode not in BATCHING_MODES:
            raise ConfigError(f"batching must be one of {BATCHING_MODES}, got {mode!r}", path=f"{self.config_section}.batching", source=source)
        self.batching: str = mode
        stray = sorted(k for k in params if k != "batching" and k not in _MODE_KEYS[mode])
        if stray:
            raise ConfigError(
                f"key(s) {stray} do not apply to batching: {mode} (accepted: {sorted(_MODE_KEYS[mode])})",
                path=self.config_section,
                source=source,
            )
        if mode == "fixed_batch_zero_pad":
            self.model_batch = self._positive("batch_size", self.require_param("batch_size", int))
            self.batch_size = self.model_batch  # records per process() call == one model batch
        elif mode == "sample_budget":
            self.max_batch_samples = self._positive("max_batch_samples", self.require_param("max_batch_samples", int))
            self.max_count = self._positive("max_count", self.require_param("max_count", int))
            self.batch_size = self._positive("chunk", params.get("chunk", 256))
        else:
            self.batch_size = self._positive("chunk", params.get("chunk", 64))

    def _positive(self, key: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigError(f"{key} must be a positive integer, got {value!r}", path=f"{self.config_section}.{key}", source=str(self.rundir.run_yaml))
        return value

    # -- Step hooks ----------------------------------------------------------------

    def setup(self, cfg: dict, device: str | None) -> None:
        self.device = device
        if self.backend is None:
            self.backend = TorchDistillMOSBackend(device)

    def extra_summary(self) -> list[tuple[str, Any]]:
        if self.batching == "fixed_batch_zero_pad":
            detail = f"batch_size {self.model_batch}"
        elif self.batching == "sample_budget":
            detail = f"max_batch_samples {self.max_batch_samples}, max_count {self.max_count}, chunk {self.batch_size}"
        else:
            detail = "one clip per model call"
        return [("batching", f"{self.batching} ({detail})"), ("model batches", self._n_model_batches)]

    def label(self, clips: Sequence[ClipRef]) -> Iterator[tuple[str, Mapping[str, Any]]]:
        if self.batching == "per_clip":
            yield from self._label_per_clip(clips)
        elif self.batching == "fixed_batch_zero_pad":
            yield from self._label_fixed(clips)
        else:
            yield from self._label_budget(clips)

    # -- modes ---------------------------------------------------------------------

    def _label_per_clip(self, clips: Sequence[ClipRef]) -> Iterator[tuple[str, Mapping[str, Any]]]:
        for clip in clips:
            try:
                wav = self._load(clip)
            except AudioError as exc:
                yield clip.file_id, self.failure(str(exc))
                continue
            yield from self._score([wav], [clip.file_id])

    def _label_fixed(self, clips: Sequence[ClipRef]) -> Iterator[tuple[str, Mapping[str, Any]]]:
        for start in range(0, len(clips), self.model_batch):
            wavs: list[np.ndarray] = []
            ids: list[str] = []
            for clip in clips[start : start + self.model_batch]:
                try:
                    wavs.append(self._load(clip))
                except AudioError as exc:
                    yield clip.file_id, self.failure(str(exc))  # drops out of the batch
                    continue
                ids.append(clip.file_id)
            if wavs:
                yield from self._score(wavs, ids)

    def _label_budget(self, clips: Sequence[ClipRef]) -> Iterator[tuple[str, Mapping[str, Any]]]:
        # Header lengths, short -> long; a batch grows while within budget.
        lens: list[int] = []
        usable: list[int] = []
        for k, clip in enumerate(clips):
            try:
                lens.append(probe(clip.degraded).frames)
            except AudioError as exc:
                yield clip.file_id, self.failure(str(exc))
                lens.append(0)
                continue
            usable.append(k)
        order = sorted(usable, key=lambda k: lens[k])
        i = 0
        while i < len(order):
            batch_idx: list[int] = []
            longest = 0
            while i < len(order):
                candidate = max(longest, lens[order[i]])
                if batch_idx and ((len(batch_idx) + 1) * candidate > self.max_batch_samples or len(batch_idx) >= self.max_count):
                    break
                batch_idx.append(order[i])
                longest = candidate
                i += 1
            wavs, ids = [], []
            for k in batch_idx:
                try:
                    wavs.append(self._load(clips[k]))
                except AudioError as exc:
                    yield clips[k].file_id, self.failure(str(exc))
                    continue
                ids.append(clips[k].file_id)
            if wavs:
                yield from self._score(wavs, ids)

    # -- shared ----------------------------------------------------------------------

    def _load(self, clip: ClipRef) -> np.ndarray:
        wav, sr = load_audio(clip.degraded, sr=None, mono=True, dtype=np.float32)
        if sr != TARGET_SR:
            wav = _resample_torchaudio(wav, sr, TARGET_SR)
        return np.ascontiguousarray(wav, dtype=np.float32)

    def _score(self, wavs: Sequence[np.ndarray], ids: Sequence[str]) -> Iterator[tuple[str, Mapping[str, Any]]]:
        assert self.backend is not None, "setup() was not called"
        batch = zero_pad(wavs)
        self._n_model_batches += 1
        try:
            scores = list(self.backend(batch))
        except Exception as exc:
            raise ContractError(
                f"step '{self.step_name}': DistillMOS backend failed on a batch of {len(ids)} clip(s) "
                f"[{', '.join(ids[:20])}{', ...' if len(ids) > 20 else ''}]: {exc}"
            ) from exc
        if len(scores) != len(ids):
            raise ContractError(f"step '{self.step_name}': backend returned {len(scores)} score(s) for {len(ids)} clip(s)")
        for fid, score in zip(ids, scores, strict=True):
            value = float(score)
            if not math.isfinite(value):
                yield fid, self.failure(f"model returned {value}")
            else:
                yield fid, {"distillmos": value}
