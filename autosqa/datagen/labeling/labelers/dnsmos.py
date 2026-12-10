"""DNSMOS P.835 through ``speechmos.dnsmos`` (``ovrl``, ``sig``, ``bak``).

``speechmos`` decodes each file itself (``librosa.load(path, sr=16000)``),
tiles clips shorter than 9.01 s and averages 1 s hops; the labeler hands it
paths in record order, in chunks of ``chunk`` records (progress granularity),
and reads the three P.835 fields. A row lacking one of them is a contract
error, never a silent ``0.0``.

ONNX Runtime sessions
    ``speechmos`` builds its two ``ort.InferenceSession`` objects with no options
    and offers no hook for them. The released scores were made with
    ``ort.InferenceSession`` replaced process-wide to set ``intra_op_num_threads =
    inter_op_num_threads = 1`` (works around an affinity failure under SLURM)
    and to prefer the CUDA provider. :class:`SpeechmosDNSMOSBackend` reproduces
    the same session options, but only while it constructs the one ``DNSMOS``
    object: the attribute is restored right after, and the object is installed
    as ``speechmos.dnsmos.dnsmos`` so that ``run()`` reuses it instead of
    building unpatched sessions. Providers: CUDA then CPU when CUDA is
    available to ONNX Runtime, CPU only otherwise or when ``device`` is
    ``"cpu"``.

``backend`` (constructor argument) replaces speechmos: any callable taking a
list of paths and returning one mapping per path with ``ovrl_mos``,
``sig_mos`` and ``bak_mos``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from autosqa.core.errors import ContractError
from autosqa.core.registry import LABELERS
from autosqa.core.rundir import RunDir
from autosqa.datagen.labeling.base import BulkLabeler, ClipRef

__all__ = ["DNSMOSLabeler", "SpeechmosDNSMOSBackend"]

TARGET_SR = 16000
Backend = Callable[[Sequence[str]], Sequence[Mapping[str, Any]]]


class SpeechmosDNSMOSBackend:
    """``speechmos.dnsmos.run`` with the two sessions built under per-session options (see the module docstring)."""

    def __init__(self, device: str | None = None):
        try:
            import onnxruntime as ort
            from speechmos import dnsmos as sm
        except ImportError as exc:
            raise ContractError(
                f"the dnsmos labeler needs speechmos and onnxruntime (pip install 'autosqa[datagen]'): {exc}"
            ) from exc
        available = list(ort.get_available_providers())
        if device is not None and str(device).startswith("cpu"):
            providers = ["CPUExecutionProvider"]
        else:
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        models_dir = os.path.join(os.path.dirname(os.path.abspath(sm.__file__)), "dnsmos_models")
        primary = os.path.join(models_dir, "sig_bak_ovr.onnx")
        p808 = os.path.join(models_dir, "model_v8.onnx")
        original = ort.InferenceSession

        def session(path: str, sess_options: Any = None, providers_: Any = None, **kw: Any) -> Any:
            if sess_options is None:
                sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 1
            sess_options.inter_op_num_threads = 1
            return original(path, sess_options=sess_options, providers=providers_ or providers, **kw)

        ort.InferenceSession = session  # scoped: only the two sessions below are built under it
        try:
            model = sm.DNSMOS(primary, p808)
        finally:
            ort.InferenceSession = original
        sm.dnsmos = model  # run() keeps this instance (same primary_model_path) instead of rebuilding
        self._sm = sm
        self.providers = providers

    def __call__(self, paths: Sequence[str]) -> list[Mapping[str, Any]]:
        return list(self._sm.run(list(paths), sr=TARGET_SR, return_df=False))


@LABELERS.register("dnsmos")
class DNSMOSLabeler(BulkLabeler):
    """See the module docstring. Provides ``dnsmos_ovrl``, ``dnsmos_sig``, ``dnsmos_bak`` (scalars, 1-5)."""

    name = "dnsmos"
    impl_version = 1
    requires = frozenset({"audio:degraded"})
    provides: ClassVar[dict[str, str]] = {"dnsmos_ovrl": "scalar", "dnsmos_sig": "scalar", "dnsmos_bak": "scalar"}
    config_keys = frozenset({"chunk"})
    #: provided field -> key of the speechmos result row
    FIELDS: ClassVar[dict[str, str]] = {"dnsmos_ovrl": "ovrl_mos", "dnsmos_sig": "sig_mos", "dnsmos_bak": "bak_mos"}

    def __init__(self, run: RunDir, *, backend: Backend | None = None, **kwargs: Any):
        super().__init__(run, **kwargs)
        self.backend: Backend | None = backend
        chunk = self.params.get("chunk", 512)
        if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
            from autosqa.core.config import ConfigError

            raise ConfigError(f"chunk must be a positive integer, got {chunk!r}", path=f"{self.config_section}.chunk", source=str(run.run_yaml))
        self.batch_size = chunk
        self._n_calls = 0

    def setup(self, cfg: dict, device: str | None) -> None:
        self.device = device
        if self.backend is None:
            self.backend = SpeechmosDNSMOSBackend(device)

    def extra_summary(self) -> list[tuple[str, Any]]:
        return [("chunk", self.batch_size), ("speechmos calls", self._n_calls)]

    def label_all(self, clips: Sequence[ClipRef]) -> Mapping[str, Mapping[str, Any]]:
        assert self.backend is not None, "setup() was not called"
        paths = [str(clip.degraded) for clip in clips]
        self._n_calls += 1
        rows = list(self.backend(paths))
        if len(rows) != len(paths):
            raise ContractError(f"step '{self.step_name}': backend returned {len(rows)} row(s) for {len(paths)} path(s)")
        out: dict[str, Mapping[str, Any]] = {}
        for clip, row in zip(clips, rows, strict=True):
            if not isinstance(row, Mapping):
                raise ContractError(f"step '{self.step_name}': result for '{clip.file_id}' is {type(row).__name__}, not a mapping")
            missing = [key for key in self.FIELDS.values() if key not in row]
            if missing:
                raise ContractError(
                    f"step '{self.step_name}': result for '{clip.file_id}' lacks {missing} (has {sorted(row)})"
                )
            values = {field: float(row[key]) for field, key in self.FIELDS.items()}
            bad = [field for field, value in values.items() if not math.isfinite(value)]
            if bad:
                out[clip.file_id] = self.failure(f"dnsmos returned {[values[f] for f in bad]} for {bad}")
            else:
                out[clip.file_id] = values
        return out
