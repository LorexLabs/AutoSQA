"""The labeler protocol: an expert model as a resumable :class:`~autosqa.core.step.Step`.

A *labeler* reads the records of one upstream step, looks at the audio (and/or
manifest columns) of every clip and writes one record per clip with the fields
it ``provides``. Labelers form a **set, not a chain**: each instance owns its own
step directory ``steps/label.<id>/`` (``steps/label.<id>@<CODE>/`` when it runs
on a clean corpus), so re-running one labeler touches one file and the extract
step joins them by ``file_id``.

Writing one
-----------
Subclass :class:`PerClipLabeler` (one clip at a time, optionally in a process
pool) or :class:`BulkLabeler` (the whole batch at once, for models with their
own batching) -- or :class:`Labeler` directly when you want to control batching
yourself -- and set four class attributes::

    class Pesq(PerClipLabeler):
        name = "pesq"                                   # registry name and default instance id
        requires = frozenset({"audio:degraded", "audio:clean"})
        provides = {"pesq": "scalar"}                   # field -> dimension kind
        config_keys = frozenset({"mode"})               # parameters accepted under labelers.<id>

        def label_one(self, clip):
            clean, degraded, sr = load_pair(clip, sr=16000)
            return {"pesq": float(pesq(sr, clean, degraded, self.params["mode"]))}

``requires`` is a subset of ``{"audio:degraded", "audio:clean", "manifest:<col>"}``
and is checked against every input record before any model is loaded; a record
lacking a required field, or naming an audio file that does not exist, stops the
run with the list of offending ids. The clean reference of a degraded clip is
the record's ``audio_path``, resolved against the ``audio_root`` of the corpus
the record names in ``corpus`` (``corpora.<CODE>.audio_root`` of ``run.yaml``; the
injector writes one step for all corpora), or against the run directory for a
record without a ``corpus`` field. ``provides`` maps each output field to the
name of a dimension kind; :func:`check_provides` compares it with the dimension
declarations before a run.

A labeler whose fields come from its configuration (one generic class used
with different field lists, e.g. scores read from a table) overrides the
classmethod :meth:`Labeler.provides_for` instead of setting ``provides``::

    class FromColumns(BulkLabeler):
        name = "from_columns"
        requires = frozenset()
        config_keys = frozenset({"fields"})

        @classmethod
        def provides_for(cls, params):
            return dict(params["fields"])          # labelers.<id>.fields: {snr: scalar}

Every instance then carries its own ``self.provides`` (used for validation,
the output records and the summary), and the preflight checks the dimensions
against what each configured instance provides.

Configuration
-------------
Every instance is configured under ``labelers.<id>`` in ``run.yaml``::

    labelers:
      distillmos: {use: distillmos, batching: fixed_batch_zero_pad, batch_size: 16}
      pesq_wb:    {use: ./my_labelers.py:Pesq, mode: wb, workers: 16}

``use`` is a registry spec (defaults to the id); ``max_error_rate``, ``workers``
and ``chunksize`` are understood by the base class; every other key must be
listed in the class's ``config_keys`` (an unknown key is a
:class:`~autosqa.core.errors.ConfigError`, so a typo cannot be ignored). The
section is a mapping keyed by instance id, because the step machinery
fingerprints a step by the dotted path of its section and ``autosqa run status``
re-reads that path from ``run.yaml`` without importing any class.

Failures
--------
A labeler marks a clip it cannot score by returning ``{"error": reason}`` (or
raising :class:`ClipFailure`, or letting an :class:`~autosqa.core.audio.AudioError`
escape from ``label_one``); the record is written with every provided field
``None`` and ``error`` set. Failures are counted, printed in the step summary and
gated by ``max_error_rate`` (fraction of records; package default ``0.0`` -- any
failure aborts; a preset may raise it). With a threshold of zero the run aborts
at the first failing batch; otherwise :meth:`Labeler.finalize` checks the rate
over the whole output and raises :class:`LabelError` naming the failed ids. Any
other exception (a model crash, a bug) propagates and aborts the run: only what
a labeler explicitly declares a per-clip failure is ever skipped.
"""

from __future__ import annotations

import multiprocessing as mp
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from autosqa.core.audio import AudioError
from autosqa.core.config import MISSING, ConfigError, get_path
from autosqa.core.errors import AutoSQAError, ContractError
from autosqa.core.registry import LABELERS, PLUGIN_MODULE_PREFIX
from autosqa.core.rundir import RunDir, validate_step_name
from autosqa.core.step import Step
from autosqa.dimensions.spec import DimensionSpec

__all__ = [
    "BASE_KEYS",
    "DEFAULT_DEGRADED_STEP",
    "ERROR_FIELD",
    "NON_LABELER_PRODUCERS",
    "ON_MODES",
    "STEP_PREFIX",
    "BulkLabeler",
    "ClipFailure",
    "ClipRef",
    "LabelError",
    "Labeler",
    "PerClipLabeler",
    "check_provides",
    "format_ids",
    "labeler_provides",
    "labeler_step_name",
    "summary_block",
]

#: Upstream step a labeler reads when it runs on the degraded audio (the injector's output).
DEFAULT_DEGRADED_STEP = "inject"
#: Step directories are ``steps/label.<id>``.
STEP_PREFIX = "label."
#: Output field carrying the failure reason (``None`` on success). Not ``_error``: keys starting
#: with ``_`` are reserved by :class:`~autosqa.core.step.Step`.
ERROR_FIELD = "error"
#: What the labeler runs on: the injector output (``degraded_path``) or the clean corpus (``audio_path``).
ON_MODES = ("degraded", "clean")
#: Dimension ``source`` producers that are not labelers (manifest columns, the injector's events).
NON_LABELER_PRODUCERS = frozenset({"manifest", "inject"})
#: Keys of ``labelers.<id>`` handled by the base class; everything else must be in ``config_keys``.
BASE_KEYS = frozenset({"use", "id", "max_error_rate", "workers", "chunksize"})

_LIST_LIMIT = 20
_REQUIRE_RE = re.compile(r"^(audio:(degraded|clean)|manifest:[A-Za-z_][A-Za-z0-9_]*)$")
_INSTANCE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*(@[A-Za-z0-9][A-Za-z0-9_.\-]*)?")


def format_ids(ids: Sequence[Any], limit: int = _LIST_LIMIT) -> str:
    """``a, b, c`` or ``a, b, ... (+N more)`` for messages that list offending ids."""
    items = [str(x) for x in ids]
    if len(items) <= limit:
        return ", ".join(items)
    return ", ".join(items[:limit]) + f", ... (+{len(items) - limit} more)"


def summary_block(title: str, items: Sequence[tuple[str, Any]], notes: Sequence[str] = ()) -> str:
    """The one-block summary every step prints when it finishes (same layout as the other stages)."""
    width = max((len(k) for k, _ in items), default=0)
    lines = [f"== {title} =="]
    lines.extend(f"  {k:<{width}}  {v}" for k, v in items)
    lines.extend(f"  - {n}" for n in notes)
    return "\n".join(lines)


def labeler_step_name(instance_id: str) -> str:
    """``label.<instance_id>``; the id may carry an ``@<CODE>`` suffix for a clean-corpus run."""
    if not isinstance(instance_id, str) or not _INSTANCE_RE.fullmatch(instance_id):
        raise ContractError(
            f"invalid labeler instance id {instance_id!r}: letters, digits, '_', '.', '-', "
            "optionally followed by one '@<corpus code>'"
        )
    return validate_step_name(f"{STEP_PREFIX}{instance_id}")


def labeler_provides(
    cls: type[Labeler], params: Mapping[str, Any], *, section: str | None = None, source: str | None = None
) -> dict[str, str]:
    """``cls.provides_for(params)``, validated: a non-empty mapping of identifier field -> kind name.

    ``params`` is the labeler's configuration section without the base keys.
    A :class:`ConfigError` raised by ``provides_for`` without a key path gets
    ``section`` (``labelers.<id>``) attached, so the message points at the YAML.
    """
    where = f"labeler {cls.__module__}.{cls.__qualname__}"
    try:
        provides = cls.provides_for(params)
    except ConfigError as exc:
        if exc.path is None and section is not None:
            raise ConfigError(str(exc), path=section, source=source) from None
        raise
    if not isinstance(provides, Mapping) or not provides:
        raise ContractError(f"{where}: 'provides' must be a non-empty mapping of field -> kind name, got {provides!r}")
    key_field = getattr(cls, "key_field", "file_id")
    for field, kind in provides.items():
        if not isinstance(field, str) or not field.isidentifier():
            raise ContractError(f"{where}: provided field {field!r} is not an identifier")
        if field in (key_field, ERROR_FIELD):
            raise ContractError(f"{where}: '{field}' is reserved and cannot be a provided field")
        if not isinstance(kind, str) or not kind:
            raise ContractError(f"{where}: kind of provided field '{field}' must be a non-empty string")
    return dict(provides)


@dataclass(frozen=True)
class ClipRef:
    """One clip as seen by a labeler.

    ``degraded`` is the audio to label (the injector's output, or the clean file
    itself when the labeler runs on a clean corpus); ``clean`` the clean
    reference when the record has one, else ``None``; ``meta`` the whole input
    record with the manifest columns at the top level (``meta["transcript"]``
    works on a scanned corpus record and on an injector record alike).
    """

    file_id: str
    degraded: Path
    clean: Path | None
    meta: Mapping[str, Any]


def _flat_view(rec: Mapping[str, Any]) -> dict[str, Any]:
    """The record with the manifest columns at the top level.

    A scanned clean-corpus record is flat already; an injector record keeps the
    manifest columns under ``meta``. Both give ``view["gender"]``; a top-level
    field wins over a manifest column of the same name.
    """
    nested = rec.get("meta")
    return {**nested, **rec} if isinstance(nested, Mapping) else dict(rec)


class ClipFailure(Exception):
    """Raised by a labeler to mark one clip as failed (counted, gated by ``max_error_rate``)."""


class LabelError(AutoSQAError):
    """Too many clips failed: ``rate`` exceeds the ``max_error_rate`` in force. Lists the failed ids."""

    def __init__(self, step: str, failed: Sequence[tuple[str, str]], rate: float, threshold: float, n_records: int):
        self.step = step
        self.failed = list(failed)
        self.rate = rate
        self.threshold = threshold
        self.n_records = n_records
        shown = "; ".join(f"{fid}: {reason}" for fid, reason in self.failed[:_LIST_LIMIT])
        more = f"; ... (+{len(self.failed) - _LIST_LIMIT} more)" if len(self.failed) > _LIST_LIMIT else ""
        super().__init__(
            f"step '{step}': {len(self.failed)} of {n_records} clip(s) failed ({rate:.2%}), above "
            f"max_error_rate {threshold:.2%}: {shown}{more}. Fix the inputs, or raise labelers.<id>.max_error_rate "
            "in run.yaml (a gate is not fingerprinted: the step stays up to date and completes on the next run) "
            "or pass --max-error-rate for this run only."
        )


class Labeler(Step):
    """Base class of every labeler; see the module docstring.

    Class attributes: ``name`` (registry name, default instance id), ``requires``,
    ``provides`` (or the classmethod :meth:`provides_for`), ``config_keys``, plus
    the :class:`~autosqa.core.step.Step` ones (``impl_version``, ``batch_size`` =
    records handed to one :meth:`label` call). Instance attributes set from
    configuration: ``params`` (the section without the base keys),
    ``provides`` (what :meth:`provides_for` returned for ``params``),
    ``max_error_rate``, ``workers``, ``chunksize``; ``on``, ``audio_root`` and
    ``instance_id`` from the constructor.
    """

    name: ClassVar[str]
    requires: ClassVar[frozenset[str]] = frozenset({"audio:degraded"})
    provides: ClassVar[dict[str, str]] = {}
    config_keys: ClassVar[frozenset[str]] = frozenset()
    key_field: ClassVar[str] = "file_id"
    batch_size: ClassVar[int] = 64
    inputs: ClassVar[tuple[str, ...]] = (DEFAULT_DEGRADED_STEP,)

    def __init__(
        self,
        run: RunDir,
        *,
        instance_id: str | None = None,
        inputs: Sequence[str] | None = None,
        config_section: str | None = None,
        on: str = "degraded",
        audio_root: str | Path | None = None,
    ):
        super().__init__(run)
        cls = type(self)
        iid = instance_id if instance_id is not None else cls.name
        self.step_name = labeler_step_name(iid)
        self.instance_id = iid
        self.config_section = config_section or f"labelers.{iid.split('@', 1)[0]}"
        # The gate: not fingerprinted, recorded in the sidecar and re-evaluated on every run (core/step.py).
        self.gate_keys = (f"{self.config_section}.max_error_rate",)
        self.gate_defaults = {self.gate_keys[0]: 0.0}
        if inputs is not None:
            if isinstance(inputs, str) or not inputs or not all(isinstance(x, str) and x for x in inputs):
                raise ContractError(f"step '{self.step_name}': inputs must be a non-empty sequence of step names")
            self.inputs = tuple(inputs)
        if on not in ON_MODES:
            raise ContractError(f"step '{self.step_name}': on must be one of {ON_MODES}, got {on!r}")
        self.on = on
        self.audio_root = Path(audio_root) if audio_root is not None else run.path
        self._audio_root_given = audio_root is not None
        self._corpus_roots: dict[str, Path] = {}
        self.max_error_rate_override: float | None = None
        self.device: str | None = None
        self._validate_class()
        self._read_section()
        self.provides = labeler_provides(  # type: ignore[misc]  (per instance; the class attribute is the default)
            cls, self.params, section=self.config_section, source=str(self.rundir.run_yaml)
        )

    # -- configuration -----------------------------------------------------------

    def _validate_class(self) -> None:
        cls = type(self)
        where = f"labeler {cls.__module__}.{cls.__qualname__}"
        if isinstance(cls.requires, str) or not all(isinstance(r, str) and _REQUIRE_RE.match(r) for r in cls.requires):
            raise ContractError(
                f"{where}: 'requires' must be a set of 'audio:degraded', 'audio:clean' or 'manifest:<column>', "
                f"got {cls.requires!r}"
            )
        if self.on == "clean" and {"audio:degraded", "audio:clean"} <= set(cls.requires):
            raise ContractError(
                f"step '{self.step_name}': this labeler compares the degraded audio with the clean reference; "
                "on a clean corpus both would be the same file"
            )
        if not isinstance(cls.config_keys, frozenset | set) or not all(isinstance(k, str) for k in cls.config_keys):
            raise ContractError(f"{where}: 'config_keys' must be a set of parameter names")

    def _read_section(self) -> None:
        source = str(self.rundir.run_yaml)
        raw = get_path(self.rundir.config.raw, self.config_section)
        if raw is MISSING or raw is None:
            raise ConfigError(
                f"labeler '{self.instance_id}' has no configuration section; add "
                f"'{self.config_section}: {{use: {type(self).name}}}' (labelers is a mapping keyed by instance id)",
                path=self.config_section,
                source=source,
            )
        section = self.cfg  # deep copy; raises ConfigError when it is not a mapping
        cls = type(self)
        unknown = sorted(k for k in section if k not in BASE_KEYS and k not in cls.config_keys)
        if unknown:
            allowed = sorted(BASE_KEYS | set(cls.config_keys))
            raise ConfigError(
                f"unknown key(s) {unknown} for labeler '{cls.name}'; allowed: {allowed}",
                path=self.config_section,
                source=source,
            )
        use = section.get("use")
        if use is not None:
            if not isinstance(use, str) or not use:
                raise ConfigError("use must be a registry spec string", path=f"{self.config_section}.use", source=source)
            if ":" not in use and use in LABELERS and LABELERS.get(use) is not cls:
                raise ConfigError(
                    f"section says use: {use} but this step is a {cls.__module__}.{cls.__qualname__}",
                    path=f"{self.config_section}.use",
                    source=source,
                )
        rate = section.get("max_error_rate", 0.0)
        if isinstance(rate, bool) or not isinstance(rate, int | float) or not 0.0 <= float(rate) <= 1.0:
            raise ConfigError(
                f"max_error_rate must be a fraction in [0, 1], got {rate!r}",
                path=f"{self.config_section}.max_error_rate",
                source=source,
            )
        self.max_error_rate = float(rate)
        self.workers = self._positive_int(section, "workers", 1, source)
        self.chunksize = self._positive_int(section, "chunksize", 8, source)
        self.params: dict[str, Any] = {k: v for k, v in section.items() if k not in BASE_KEYS}

    def _positive_int(self, section: Mapping, key: str, default: int, source: str) -> int:
        value = section.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigError(f"{key} must be a positive integer, got {value!r}", path=f"{self.config_section}.{key}", source=source)
        return value

    @classmethod
    def provides_for(cls, params: Mapping[str, Any]) -> Mapping[str, str]:
        """The fields an instance configured with ``params`` writes, as ``{field: kind name}``.

        ``params`` is the ``labelers.<id>`` section without the base keys. The
        default returns the class attribute ``provides``; override it when the
        fields come from the configuration (raise :class:`ConfigError` for a bad
        parameter). It is also called by the preflight, which never constructs
        the labeler, so it must not load anything.
        """
        return cls.provides

    def require_param(self, key: str, type_: Any = None) -> Any:
        """A parameter that the computation needs: :class:`ConfigError` when absent or of the wrong type."""
        if key not in self.params:
            raise ConfigError("missing required key", path=f"{self.config_section}.{key}", source=str(self.rundir.run_yaml))
        value = self.params[key]
        if type_ is not None:
            types = type_ if isinstance(type_, tuple) else (type_,)
            if isinstance(value, bool) and bool not in types or not isinstance(value, types):
                expected = " or ".join(t.__name__ for t in types)
                raise ConfigError(
                    f"expected {expected}, got {type(value).__name__} ({value!r})",
                    path=f"{self.config_section}.{key}",
                    source=str(self.rundir.run_yaml),
                )
        return value

    @property
    def max_error_rate_in_force(self) -> float:
        """The configured ``max_error_rate`` unless a run-time override (``--max-error-rate``) was set."""
        return self.max_error_rate if self.max_error_rate_override is None else float(self.max_error_rate_override)

    def gate_limit(self, key: str) -> float:
        """``max_error_rate`` in force (the ``--max-error-rate`` override wins, for this run only)."""
        if key == self.gate_keys[0] and self.max_error_rate_override is not None:
            return float(self.max_error_rate_override)
        return super().gate_limit(key)

    @property
    def degraded_field(self) -> str:
        """Record field holding the audio to label: ``degraded_path`` or, on a clean corpus, ``audio_path``."""
        return "audio_path" if self.on == "clean" else "degraded_path"

    # -- hooks -------------------------------------------------------------------

    def label(self, clips: Sequence[ClipRef]) -> Iterator[tuple[str, Mapping[str, Any]]]:
        """Yield ``(file_id, fields)`` for every clip, in any order.

        ``fields`` holds every provided field, or ``{"error": reason}`` (see
        :meth:`failure`) for a clip that could not be scored. Values must be
        plain Python numbers/strings (numpy scalars are converted).
        """
        raise NotImplementedError(f"labeler '{self.step_name}' must implement label()")

    def close(self) -> None:
        """Release resources (process pools, sessions). Called after the step is materialized."""

    def extra_summary(self) -> list[tuple[str, Any]]:
        """Additional ``(key, value)`` lines for the step summary. Optional."""
        return []

    @staticmethod
    def failure(reason: str) -> dict[str, str]:
        """The ``fields`` value that marks a clip as failed."""
        return {ERROR_FIELD: str(reason)}

    # -- Step protocol (provided) -------------------------------------------------

    def iter_inputs(self) -> Iterator[dict]:
        """The upstream records, all checked against ``requires`` before any is yielded."""
        records = list(super().iter_inputs())
        problems: list[str] = []
        for index, rec in enumerate(records):
            fid = rec.get(self.key_field) if isinstance(rec, Mapping) else None
            label = fid if isinstance(fid, str) else f"record #{index}"
            problems.extend(f"{label}: {reason}" for reason in self._record_problems(rec))
        if problems:
            raise ContractError(
                f"step '{self.step_name}': {len(problems)} input record(s) do not satisfy "
                f"requires={sorted(self.requires)} (on={self.on}): {format_ids(problems)}"
            )
        yield from records

    def _path_of(self, rec: Mapping[str, Any], field: str) -> Path | None:
        value = rec.get(field)
        if not isinstance(value, str) or not value:
            return None
        path = Path(value)
        if path.is_absolute():
            return path
        root = self._clean_root(rec) if field == "audio_path" else self.rundir.path
        return root / path

    def _clean_root(self, rec: Mapping[str, Any]) -> Path:
        """Directory a relative ``audio_path`` resolves against.

        The ``audio_root`` given to the constructor (a clean-corpus run) wins;
        otherwise a record that names its ``corpus`` (every injector record
        does) uses that corpus's ``audio_root`` from ``run.yaml``, and a record
        without one the run directory.
        """
        code = rec.get("corpus")
        if self._audio_root_given or not isinstance(code, str) or not code:
            return self.audio_root
        root = self._corpus_roots.get(code)
        if root is None:
            from autosqa.datagen.corpus.config import corpus_audio_root

            root = corpus_audio_root(self.rundir, code)  # ConfigError when run.yaml does not declare it; same as inject
            self._corpus_roots[code] = root
        return root

    def _record_problems(self, rec: Any) -> list[str]:
        if not isinstance(rec, Mapping):
            return ["not a mapping"]
        reasons = []
        for req in sorted(self.requires):
            if req.startswith("audio:"):
                field = self.degraded_field if req == "audio:degraded" else "audio_path"
                path = self._path_of(rec, field)
                if path is None:
                    reasons.append(f"missing '{field}'")
                elif not path.is_file():
                    reasons.append(f"{field} not found: {path}")
            else:
                col = req.split(":", 1)[1]
                if _flat_view(rec).get(col) is None:
                    reasons.append(f"missing manifest column '{col}'")
        return reasons

    def clip_ref(self, rec: Mapping[str, Any]) -> ClipRef:
        """Build the :class:`ClipRef` of one (already validated) input record."""
        degraded = self._path_of(rec, self.degraded_field)
        if degraded is None:
            raise ContractError(f"step '{self.step_name}': record '{rec.get(self.key_field)}' lacks '{self.degraded_field}'")
        if self.on == "clean":
            clean = degraded
        elif "audio:clean" in self.requires:
            clean = self._path_of(rec, "audio_path")
        else:  # informational only: a labeler that does not require the clean file must not fail over it
            try:
                clean = self._path_of(rec, "audio_path")
            except ConfigError:
                clean = None
        return ClipRef(file_id=str(rec[self.key_field]), degraded=degraded, clean=clean, meta=_flat_view(rec))

    def process(self, batch: list[dict]) -> list[dict]:
        clips = [self.clip_ref(rec) for rec in batch]
        expected = {clip.file_id for clip in clips}
        results: dict[str, dict] = {}
        for fid, fields in self.label(clips):
            if fid not in expected:
                raise ContractError(f"step '{self.step_name}': label() returned a result for unknown clip '{fid}'")
            if fid in results:
                raise ContractError(f"step '{self.step_name}': label() returned two results for clip '{fid}'")
            if not isinstance(fields, Mapping):
                raise ContractError(f"step '{self.step_name}': label() returned {type(fields).__name__} for '{fid}', not a mapping")
            results[fid] = dict(fields)
        outputs = []
        failed: list[tuple[str, str]] = []
        for clip in clips:
            if clip.file_id not in results:
                raise ContractError(f"step '{self.step_name}': label() returned no result for clip '{clip.file_id}'")
            rec = self._output_record(clip.file_id, results[clip.file_id])
            if rec[ERROR_FIELD] is not None:
                failed.append((clip.file_id, rec[ERROR_FIELD]))
            outputs.append(rec)
        if failed and self.max_error_rate_in_force <= 0.0:
            # Zero tolerance: stop at the first failing batch rather than after hours of work.
            raise LabelError(self.step_name, failed, len(failed) / len(outputs), 0.0, len(outputs))
        return outputs

    def _output_record(self, fid: str, fields: dict) -> dict:
        provides = self.provides
        if ERROR_FIELD in fields:
            reason = fields[ERROR_FIELD]
            if not isinstance(reason, str) or not reason.strip():
                raise ContractError(f"step '{self.step_name}': failure reason for '{fid}' must be a non-empty string")
            valued = [f for f in provides if fields.get(f) is not None]
            stray = [k for k in fields if k != ERROR_FIELD and k not in provides]
            if valued or stray:
                raise ContractError(
                    f"step '{self.step_name}': failed clip '{fid}' must carry only the error (got values for "
                    f"{valued + stray})"
                )
            return {self.key_field: fid, **{f: None for f in provides}, ERROR_FIELD: reason.strip()}
        missing = [f for f in provides if f not in fields]
        extra = [k for k in fields if k not in provides]
        if missing or extra:
            raise ContractError(
                f"step '{self.step_name}': result for '{fid}' must hold exactly the provided fields "
                f"{sorted(provides)}: missing {missing}, unexpected {extra}"
            )
        out: dict[str, Any] = {self.key_field: fid}
        for field in provides:
            value = fields[field]
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, float) and value != value:
                raise ContractError(
                    f"step '{self.step_name}': result for '{fid}' has NaN in '{field}'; return failure(reason) instead"
                )
            out[field] = value
        out[ERROR_FIELD] = None
        return out

    def finalize(self, records: list[dict]) -> None:
        try:
            failed = [(r[self.key_field], r[ERROR_FIELD]) for r in records if r.get(ERROR_FIELD) is not None]
            n = len(records)
            rate = len(failed) / n if n else 0.0
            threshold = self.max_error_rate_in_force
            self.gate_measured[self.gate_keys[0]] = rate
            self._print_summary(records, failed, rate, threshold)
            if failed and rate > threshold:
                raise LabelError(self.step_name, failed, rate, threshold, n)
        finally:
            self.close()

    def _print_summary(self, records: list[dict], failed: list[tuple[str, str]], rate: float, threshold: float) -> None:
        cls = type(self)
        verdict = "ABORT" if failed and rate > threshold else "ok"
        items: list[tuple[str, Any]] = [
            ("labeler", f"{cls.name} ({cls.__module__}.{cls.__qualname__})"),
            ("on", f"{self.on} (input step '{self.inputs[0]}', field '{self.degraded_field}')"),
            ("provides", ", ".join(f"{f}:{k}" for f, k in self.provides.items())),
            ("records in", len(records)),
            ("records out", len(records)),
            ("scored", len(records) - len(failed)),
            ("failed", f"{len(failed)} ({rate:.2%}); max_error_rate in force {threshold:.2%} -> {verdict}"),
        ]
        items.extend(self.extra_summary())
        notes = [f"failed {fid}: {reason}" for fid, reason in failed[:_LIST_LIMIT]]
        if len(failed) > _LIST_LIMIT:
            notes.append(f"... {len(failed) - _LIST_LIMIT} more failed clip(s)")
        print(summary_block(self.step_name, items, notes), flush=True)


# -- process-pool labelers -----------------------------------------------------------

_WORKER: PerClipLabeler | None = None


def _init_worker(recipe: Mapping[str, Any]) -> None:
    """Rebuild the labeler inside a spawned worker from its recipe (see :meth:`PerClipLabeler.worker_recipe`).

    A spawned process starts with empty registries and without the plug-in
    modules of the parent, so the instance is never pickled: the worker
    imports the built-ins, resolves the class through the registry (a plug-in
    file is imported by path) and constructs the labeler from ``run.yaml``.
    """
    global _WORKER
    import autosqa.builtins  # noqa: F401

    cls = LABELERS.get(recipe["spec"])
    labeler = cls(
        RunDir(recipe["run"]),
        instance_id=recipe["instance_id"],
        inputs=recipe["inputs"],
        config_section=recipe["config_section"],
        on=recipe["on"],
        audio_root=recipe["audio_root"],
    )
    labeler.device = recipe["device"]
    labeler.worker_setup()
    _WORKER = labeler


def _safe_label_one(labeler: PerClipLabeler, clip: ClipRef) -> dict:
    try:
        return dict(labeler.label_one(clip))
    except (ClipFailure, AudioError) as exc:
        return labeler.failure(str(exc))


def _pool_label_one(clip: ClipRef) -> dict:
    assert _WORKER is not None, "worker not initialised"
    return _safe_label_one(_WORKER, clip)


class PerClipLabeler(Labeler):
    """A labeler that scores one clip at a time; ``workers > 1`` runs :meth:`label_one` in a process pool.

    Implement :meth:`label_one` and, when a model must be loaded, :meth:`worker_setup`
    (called once per worker process, or once in-process when ``workers`` is 1).
    Mark a failed clip by raising :class:`ClipFailure` or returning
    :meth:`Labeler.failure`; an :class:`~autosqa.core.audio.AudioError` counts as
    a failure too. Workers are spawned (not forked) and rebuild the labeler
    from its :meth:`worker_recipe` (the run directory, the class and the
    constructor arguments), so a plug-in loaded by file path works in a pool;
    load models in ``worker_setup`` (anything set on the parent instance
    after construction is not seen by the workers).
    """

    def __init__(self, run: RunDir, **kwargs: Any):
        super().__init__(run, **kwargs)
        self._pool: ProcessPoolExecutor | None = None

    def label_one(self, clip: ClipRef) -> Mapping[str, Any]:
        raise NotImplementedError(f"labeler '{self.step_name}' must implement label_one()")

    def worker_setup(self) -> None:
        """Load models here; runs in every worker process (and once in-process for ``workers: 1``)."""

    def worker_recipe(self) -> dict[str, Any]:
        """What a spawned worker needs to rebuild this labeler: the run, the class spec and the constructor arguments.

        The class is spelled as ``pkg.mod:Class`` for an importable module and
        as ``/abs/file.py:Class`` for a plug-in imported by file (or a script's
        ``__main__``), so a labeler written next to the preset and loaded
        through ``use: ./my_labelers.py:Cls`` works with ``workers > 1``.
        """
        cls = type(self)
        module = sys.modules.get(cls.__module__)
        file = getattr(module, "__file__", None)
        if cls.__module__.startswith(PLUGIN_MODULE_PREFIX) or cls.__module__ == "__main__":
            if not isinstance(file, str) or not file:
                raise ContractError(
                    f"step '{self.step_name}': labeler class {cls.__qualname__} comes from module '{cls.__module__}', "
                    "which has no source file; a labeler used with workers > 1 must live in an importable module or a .py file"
                )
            spec = f"{Path(file).resolve()}:{cls.__qualname__}"
        else:
            spec = f"{cls.__module__}:{cls.__qualname__}"
        if not all(p.isidentifier() for p in cls.__qualname__.split(".")):
            raise ContractError(
                f"step '{self.step_name}': labeler class '{cls.__qualname__}' is defined inside a function; "
                "a labeler used with workers > 1 must be a top-level class of its module"
            )
        return {
            "run": str(self.rundir.path),
            "spec": spec,
            "instance_id": self.instance_id,
            "inputs": tuple(self.inputs),
            "config_section": self.config_section,
            "on": self.on,
            "audio_root": str(self.audio_root) if self._audio_root_given else None,
            "device": self.device,
        }

    def setup(self, cfg: dict, device: str | None) -> None:
        self.device = device
        if self.workers <= 1:
            self.worker_setup()
            return
        self._pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(self.worker_recipe(),),
        )

    def label(self, clips: Sequence[ClipRef]) -> Iterator[tuple[str, Mapping[str, Any]]]:
        if self._pool is None:
            results = (_safe_label_one(self, clip) for clip in clips)
        else:
            results = self._pool.map(_pool_label_one, clips, chunksize=self.chunksize)
        try:
            for clip, fields in zip(clips, results, strict=True):
                yield clip.file_id, fields
        except BrokenProcessPool as exc:
            raise ContractError(
                f"step '{self.step_name}': a worker process died ({exc}). The traceback of the worker is printed above: "
                "constructing the labeler or its worker_setup() failed in the spawned process, or the process was killed "
                "(out of memory?). Fix the cause, or run with workers: 1 to see the error in this process."
            ) from exc

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None


class BulkLabeler(Labeler):
    """A labeler that scores a whole batch at once (models with their own batching, subprocess tools).

    Implement :meth:`label_all` returning ``{file_id: fields}`` for every clip of
    the batch; a clip without an entry is a contract error, a clip that could
    not be scored gets :meth:`Labeler.failure`.
    """

    def label_all(self, clips: Sequence[ClipRef]) -> Mapping[str, Mapping[str, Any]]:
        raise NotImplementedError(f"labeler '{self.step_name}' must implement label_all()")

    def label(self, clips: Sequence[ClipRef]) -> Iterator[tuple[str, Mapping[str, Any]]]:
        results = self.label_all(clips)
        if not isinstance(results, Mapping):
            raise ContractError(f"step '{self.step_name}': label_all() must return a mapping file_id -> fields")
        for clip in clips:
            if clip.file_id not in results:
                raise ContractError(f"step '{self.step_name}': label_all() returned no result for clip '{clip.file_id}'")
            yield clip.file_id, results[clip.file_id]


# -- preflight -----------------------------------------------------------------------


def check_provides(
    providers: Mapping[str, Labeler | type[Labeler] | Mapping[str, str]],
    dims: Sequence[DimensionSpec],
) -> list[str]:
    """Compare the dimensions' ``source`` fields with what the configured labelers provide.

    ``providers`` maps a labeler instance id to its instance, its class (whose
    class attribute ``provides`` is used) or the ``{field: kind}`` mapping the
    instance provides (:func:`labeler_provides`; what the preflight passes). Every
    dimension whose source is ``<id>.<field>`` (ids other than the reserved
    ``manifest`` and ``inject`` producers) must name a configured labeler that
    provides ``field`` with the dimension's own kind. Returns the problems as
    strings (empty when everything matches).
    """
    problems: list[str] = []
    for spec in dims:
        if spec.source is None:
            continue
        producer, _, field = spec.source.partition(".")
        if producer in NON_LABELER_PRODUCERS:
            continue
        labeler = providers.get(producer)
        if labeler is None:
            known = ", ".join(sorted(providers)) or "none"
            problems.append(
                f"dimension '{spec.name}': source '{spec.source}' names labeler '{producer}', which is not configured "
                f"under labelers: (configured: {known})"
            )
            continue
        provides = labeler if isinstance(labeler, Mapping) else labeler.provides
        if field not in provides:
            problems.append(
                f"dimension '{spec.name}': labeler '{producer}' does not provide '{field}' "
                f"(it provides: {', '.join(sorted(provides))})"
            )
        elif provides[field] != spec.kind:
            problems.append(
                f"dimension '{spec.name}' is of kind '{spec.kind}' but labeler '{producer}' provides "
                f"'{field}' as '{provides[field]}'"
            )
    return problems
