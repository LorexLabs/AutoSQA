"""A generic Hugging Face audio classifier (``transformers`` ``audio-classification`` pipeline) as a labeler.

One block for every "which class is this clip" model on the Hub -- emotion,
speaker gender, language, accent: name the model, map its labels to the labels
of your dimension, done. Two instances of this class with different models can
run side by side (``labelers.emotion``, ``labelers.accent``).

What it does
    Each clip is decoded by :func:`autosqa.core.audio.load_audio` (mono =
    channel mean, float32) and resampled with soxr to the sampling rate the
    model's feature extractor declares; the arrays go to the pipeline with
    ``top_k=1`` and the winning model label is translated through
    ``label_map``. The labeler provides ``label`` (categorical: the mapped
    label) and ``score`` (scalar: the model's probability of that label).

``label_map`` is required and must be total
    It maps *model label -> dimension label*. When the model loads, every label
    in its ``config.id2label`` must be a key of the map; an unmapped model label
    is an error that lists it (and the run stops before scoring anything), so a
    clip can never silently fall out of the label set. Several model labels may
    map to the same dimension label. ``autosqa datagen corpus check`` also
    verifies that the mapped values are labels of the dimension that reads them.

Parameters (``labelers.<id>``)
    ``model`` (required)
        Hub id or local directory of the model.
    ``label_map`` (required)
        ``{model label: dimension label}``, see above.
    ``revision`` (null)
        Hub revision (commit hash, tag) to pin the model. Pin it: the model
        is not a file the step can fingerprint, so a Hub model that changes
        under an unpinned ``revision`` leaves a complete step "up to date".
        The step summary prints the commit hash that was actually loaded.
    ``batch_size`` (1)
        Clips per model call. With 1 a clip's result depends on the clip only;
        larger batches are padded to their longest clip, which some models are
        not fully invariant to.

``backend`` (constructor argument) replaces the pipeline in unit tests: an
object with ``sampling_rate`` (int), ``labels`` (the model's labels) and
``__call__(list of float32 arrays) -> [(model label, score), ...]``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, ClassVar, Protocol

import numpy as np

from autosqa.core.audio import AudioError, load_audio
from autosqa.core.config import ConfigError
from autosqa.core.errors import ContractError
from autosqa.core.registry import LABELERS
from autosqa.core.rundir import RunDir
from autosqa.datagen.labeling.base import ClipRef, Labeler, format_ids

__all__ = ["ClassifierBackend", "HFAudioClassifier", "TransformersClassifierBackend"]


class ClassifierBackend(Protocol):
    """What the labeler needs of a model: its input rate, its label set, top-1 predictions and the loaded commit.

    ``commit`` is the resolved Hub commit hash of the loaded model (``None``
    when unknown, e.g. a local directory); the step summary prints it so that
    an unpinned model can be told apart from run to run.
    """

    sampling_rate: int
    labels: Sequence[str]
    commit: str | None

    def __call__(self, wavs: Sequence[np.ndarray]) -> Sequence[tuple[str, float]]: ...


class TransformersClassifierBackend:
    """``transformers.pipeline("audio-classification", model=...)`` on ``device`` (auto: CUDA when available)."""

    def __init__(self, model: str, *, revision: str | None = None, device: str | None = None):
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise ContractError(
                f"the hf_audio_classifier labeler needs transformers and torch (pip install 'autosqa[hf,datagen]'): {exc}"
            ) from exc
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.pipe = pipeline(task="audio-classification", model=model, revision=revision, device=device)
        self.sampling_rate = int(self.pipe.feature_extractor.sampling_rate)
        self.labels = [str(v) for v in self.pipe.model.config.id2label.values()]
        commit = getattr(self.pipe.model.config, "_commit_hash", None)
        self.commit: str | None = str(commit) if commit else None

    def __call__(self, wavs: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        inputs = [{"raw": np.ascontiguousarray(w, dtype=np.float32), "sampling_rate": self.sampling_rate} for w in wavs]
        outputs = self.pipe(inputs, top_k=1, batch_size=len(inputs))
        return [(str(out[0]["label"]), float(out[0]["score"])) for out in outputs]


@LABELERS.register("hf_audio_classifier")
class HFAudioClassifier(Labeler):
    """See the module docstring. Provides ``label`` (categorical) and ``score`` (scalar, 0-1)."""

    name = "hf_audio_classifier"
    impl_version = 1
    requires = frozenset({"audio:degraded"})
    provides: ClassVar[dict[str, str]] = {"label": "categorical", "score": "scalar"}
    config_keys = frozenset({"model", "label_map", "revision", "batch_size"})

    def __init__(self, run: RunDir, *, backend: ClassifierBackend | None = None, **kwargs: Any):
        super().__init__(run, **kwargs)
        self.backend: ClassifierBackend | None = backend
        source = str(run.run_yaml)
        self.model: str = self.require_param("model", str)
        if not self.model.strip():
            raise ConfigError("model must be a Hub id or a local directory", path=f"{self.config_section}.model", source=source)
        self.label_map: dict[str, str] = self.parse_label_map(self.require_param("label_map"), where=f"{self.config_section}.label_map", source=source)
        revision = self.params.get("revision")
        if revision is not None and (not isinstance(revision, str) or not revision.strip()):
            raise ConfigError(f"revision must be null or a revision string, got {revision!r}", path=f"{self.config_section}.revision", source=source)
        self.revision: str | None = revision
        model_batch = self.params.get("batch_size", 1)
        if isinstance(model_batch, bool) or not isinstance(model_batch, int) or model_batch < 1:
            raise ConfigError(f"batch_size must be a positive integer, got {model_batch!r}", path=f"{self.config_section}.batch_size", source=source)
        self.model_batch: int = model_batch
        self.batch_size = max(type(self).batch_size, model_batch)  # records per checkpoint
        self._n_calls = 0
        self._counts: dict[str, int] = {}

    # -- configuration -------------------------------------------------------------

    @staticmethod
    def parse_label_map(value: Any, *, where: str, source: str | None = None) -> dict[str, str]:
        """Validate ``label_map``: a non-empty mapping of non-empty strings to non-empty strings."""
        if not isinstance(value, Mapping) or not value:
            raise ConfigError(
                "label_map must be a non-empty mapping {model label: dimension label}, e.g. {neu: neutral, hap: happy}",
                path=where,
                source=source,
            )
        out: dict[str, str] = {}
        for key, target in value.items():
            if not isinstance(key, str) or not key.strip() or not isinstance(target, str) or not target.strip():
                raise ConfigError(
                    f"label_map entries must map a model label to a dimension label (both non-empty strings; quote "
                    f"YAML words such as yes/no/on/off), got {key!r}: {target!r}",
                    path=where,
                    source=source,
                )
            out[key] = target
        return out

    @classmethod
    def emitted_labels(cls, params: Mapping[str, Any]) -> list[str] | None:
        """The labels this instance can write into ``label`` (the values of ``label_map``); used by the preflight."""
        label_map = params.get("label_map")
        if not isinstance(label_map, Mapping):
            return None
        return sorted({str(v) for v in label_map.values()})

    # -- Step hooks ----------------------------------------------------------------

    def setup(self, cfg: dict, device: str | None) -> None:
        self.device = device
        if self.backend is None:
            self.backend = TransformersClassifierBackend(self.model, revision=self.revision, device=device)
        unmapped = [label for label in self.backend.labels if label not in self.label_map]
        if unmapped:
            raise ConfigError(
                f"model '{self.model}' has {len(unmapped)} label(s) that label_map does not cover: {format_ids(unmapped)} "
                f"(the model's labels: {format_ids(list(self.backend.labels))}). Map every model label to a label of your "
                "dimension; several may share one target",
                path=f"{self.config_section}.label_map",
                source=str(self.rundir.run_yaml),
            )
        rate = self.backend.sampling_rate
        if isinstance(rate, bool) or not isinstance(rate, int) or rate < 1:
            raise ContractError(f"step '{self.step_name}': the model reports sampling rate {rate!r}")

    def extra_summary(self) -> list[tuple[str, Any]]:
        counts = ", ".join(f"{label} {n}" for label, n in sorted(self._counts.items())) or "-"
        commit = getattr(self.backend, "commit", None) if self.backend is not None else None
        model = self.model + (f" @ {self.revision}" if self.revision else " (revision not pinned)")
        return [
            ("model", model),
            ("resolved commit", commit or "unknown (not loaded this run, or a local directory)"),
            ("model calls", self._n_calls),
            ("labels written (this run)", counts),
        ]

    def label(self, clips: Sequence[ClipRef]) -> Iterator[tuple[str, Mapping[str, Any]]]:
        assert self.backend is not None, "setup() was not called"
        for start in range(0, len(clips), self.model_batch):
            wavs: list[np.ndarray] = []
            ids: list[str] = []
            for clip in clips[start : start + self.model_batch]:
                try:
                    wav, _ = load_audio(clip.degraded, sr=self.backend.sampling_rate, mono=True, dtype=np.float32)
                except AudioError as exc:
                    yield clip.file_id, self.failure(str(exc))
                    continue
                if len(wav) == 0:
                    yield clip.file_id, self.failure("empty audio")
                    continue
                wavs.append(wav)
                ids.append(clip.file_id)
            if wavs:
                yield from self._classify(wavs, ids)

    def _classify(self, wavs: Sequence[np.ndarray], ids: Sequence[str]) -> Iterator[tuple[str, Mapping[str, Any]]]:
        assert self.backend is not None
        self._n_calls += 1
        predictions = list(self.backend(wavs))
        if len(predictions) != len(ids):
            raise ContractError(f"step '{self.step_name}': the model returned {len(predictions)} prediction(s) for {len(ids)} clip(s)")
        for fid, (model_label, score) in zip(ids, predictions, strict=True):
            if model_label not in self.label_map:
                raise ContractError(
                    f"step '{self.step_name}': the model predicted label {model_label!r} for clip '{fid}', which "
                    f"{self.config_section}.label_map does not cover (mapped: {format_ids(sorted(self.label_map))})"
                )
            value = float(score)
            if not math.isfinite(value):
                yield fid, self.failure(f"model returned score {value} for label {model_label!r}")
                continue
            label = self.label_map[model_label]
            self._counts[label] = self._counts.get(label, 0) + 1
            yield fid, {"label": label, "score": value}
