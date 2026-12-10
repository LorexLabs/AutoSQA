"""The two plug-in protocols of the injection step: :class:`Distortion` and :class:`Placement`.

Writing a distortion
--------------------
Subclass :class:`Distortion`, give it a ``name`` (the label that is written into
the events, the training targets and the evaluation vocabulary) and implement
``apply``::

    class TelephoneBand(Distortion):
        name = "Telephone band"
        span = (0.4, 0.9)                       # default span, as a ratio of the clip; None = whole clip
        defaults = {"low_hz": 300.0, "high_hz": 3400.0}

        def apply(self, seg, ctx):
            ...                                 # seg: float32 mono samples of the span
            return out, {"low_hz": self.params["low_hz"], "high_hz": self.params["high_hz"]}

and enable it with one YAML line under ``distortion.subtypes``::

    - {use: ./my_distortions.py:TelephoneBand, low_hz: 200}

``use`` is a registry spec (a built-in name such as ``Pitch``, ``pkg.mod:Class``
or ``./file.py:Class``); ``span_ratio: [a, b]`` (or ``null`` for the whole clip)
overrides the class's ``span``; every other key is a parameter and must be a key
of the class's ``defaults`` (an unknown key is a
:class:`~autosqa.core.errors.ConfigError` that names the accepted ones; a default
of :data:`REQUIRED` makes the key mandatory). A class may instead define its own
``__init__`` with explicit keyword arguments; the keys are then checked against
its signature.

``apply`` returns the processed samples and a dict of the parameters it drew
(written as ``params`` into the event; numpy scalars are converted). Randomness
comes from ``ctx.rng`` -- the per-clip stream, so results are reproducible and
independent of the processing order. ``np.random`` is seeded per clip too.
``length`` says what the output length may be: ``"preserve"`` (default) makes the
injector insist on ``len(out) == len(seg)``; ``"pad_or_trim"`` lets it trim a
longer output and, for a shorter one, replace only the beginning of the span (use
:func:`match_length` inside ``apply`` when you want zero padding instead).
``setup()`` runs once per worker process: import optional libraries there through
:func:`require_backend`, so that a missing one stops the run before any audio is
written and the message names the pip extra.

Writing a placement
-------------------
A placement decides *where* the noise goes. Any class with ``place(speech_dur,
noise, sr, rng) -> Span`` works (:class:`Placement`); constructor keyword
arguments are its YAML parameters (``noise.placement: {use: ..., key: value}``).
Two optional hooks: ``setup(dsp)`` receives the run's DSP backend once per
worker; ``accept(noise_slice, sr) -> bool`` together with an integer attribute
``max_redraws`` lets the injector re-draw a rejected placement from a separate
random sub-stream (see :mod:`autosqa.datagen.distortion.engine`).

Names
-----
A distortion ``name`` ends up inside the target line ``Distortion (1.0s–2.5s):
<name>`` and must survive being parsed back, so it may not contain ``:``, end
with a parenthesis group, contain ``, SNR`` or span several lines
(:func:`validate_distortion_name`, checked when the class is created).
"""

from __future__ import annotations

import hashlib
import inspect
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

import numpy as np

from autosqa.core.errors import AutoSQAError, ConfigError, ContractError, RegistryError
from autosqa.core.registry import DISTORTIONS, PLACEMENTS
from autosqa.dimensions.events import FRAME_PATTERN

__all__ = [
    "derived_seed",
    "GLOBAL_RNG",
    "MIN_SPAN_SEC",
    "PIP_EXTRA",
    "REQUIRED",
    "Distortion",
    "DistortionContext",
    "MissingBackendError",
    "Placement",
    "Span",
    "build_distortion",
    "build_distortions",
    "build_placement",
    "describe_class",
    "jsonable",
    "match_length",
    "require_backend",
    "time_bounds",
    "validate_distortion_name",
]

#: The pip extra that carries the optional DSP libraries of the built-in distortions.
PIP_EXTRA = "datagen"
#: Shortest span a distortion or a noise event may get (seconds); guards against an empty slice, nothing else.
MIN_SPAN_SEC = 0.05
#: Entry keys of ``distortion.subtypes[]`` that are not parameters of the class.
ENTRY_KEYS = ("use", "span_ratio")

#: The generator behind the module-level functions of :mod:`random`. The injector seeds it once per clip
#: (``random.seed(f"{seed}:{file_id}")``) and hands it to plug-ins as ``ctx.rng`` / ``rng``: libraries that
#: draw from the global ``random`` module (audiomentations does) and plug-ins that draw from ``ctx.rng``
#: therefore consume one and the same per-clip stream.
GLOBAL_RNG: random.Random = random.random.__self__  # type: ignore[attr-defined]


class _Required:
    def __repr__(self) -> str:
        return "REQUIRED"


#: Default value that marks a parameter of ``Distortion.defaults`` as mandatory.
REQUIRED: Any = _Required()


class MissingBackendError(AutoSQAError):
    """An optional library a plug-in needs is not installed. The message names the pip extra."""


def require_backend(module: str, *, needed_by: str, extra: str = PIP_EXTRA) -> Any:
    """Import ``module`` and return it, or raise :class:`MissingBackendError` naming ``extra``.

    Call it from ``setup()`` (once per worker) and again wherever the module is used.
    """
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingBackendError(
            f"{needed_by} needs the Python package '{module.split('.')[0]}', which is not installed ({exc}). "
            f"Install the optional dependencies with: pip install 'autosqa[{extra}]'"
        ) from exc


# -- names -------------------------------------------------------------------------------

_TRAILING_PARENS = re.compile(r"\([^()]*\)\s*$")


def validate_distortion_name(name: Any, where: str = "distortion") -> str:
    """Return ``name`` if it survives the target-line round trip, else raise :class:`ContractError`."""
    if not isinstance(name, str) or not name or name != name.strip():
        raise ContractError(f"{where}: 'name' must be a non-empty string without surrounding whitespace, got {name!r}")
    reason = None
    if "\n" in name or "\r" in name:
        reason = "it spans several lines"
    elif ":" in name:
        reason = "it contains ':' (the separator between the time span and the label)"
    elif ", SNR" in name:
        reason = "it contains ', SNR' (the tail that is stripped from a noise label)"
    elif _TRAILING_PARENS.search(name):
        reason = "it ends with a parenthesis group (free-text parsers read that as an annotation, not as the label)"
    else:
        match = FRAME_PATTERN.match(f"Distortion (0.0s–1.0s): {name}")
        if match is None or match.group("label") != name:
            reason = "the target line built from it does not parse back to the same label"
    if reason:
        raise ContractError(f"{where}: invalid distortion name {name!r}: {reason}")
    return name


# -- distortion --------------------------------------------------------------------------


@dataclass(frozen=True)
class DistortionContext:
    """What a distortion may look at besides the segment it processes.

    ``clip`` is the whole (read-only) clip at sample rate ``sr``; ``start`` /
    ``end`` are the sample indices of the segment inside it; ``rng`` is the
    per-clip random stream (:data:`GLOBAL_RNG`).
    """

    file_id: str
    sr: int
    clip: np.ndarray
    start: int
    end: int
    rng: random.Random


def derived_seed(ctx: DistortionContext, name: str) -> int:
    """A per-clip integer seed for a library that keeps its own random generator.

    Griffin-Lim (librosa) and the ray tracer of pyroomacoustics do not draw from
    the global ``random`` module, so seeding that module per clip does not make
    them repeatable; they take a seed of their own. This one is a hash of the
    per-clip stream's current state and ``name``: it changes with the run seed,
    the clip and every draw made before it, and it consumes no draw itself, so
    the parameters drawn from ``ctx.rng`` stay what they are. Fits a 32-bit
    ``numpy.random.RandomState`` seed.
    """
    digest = hashlib.sha256(f"{ctx.file_id}:{name}:{ctx.rng.getstate()!r}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


class Distortion:
    """Base class of every distortion; see the module docstring."""

    name: ClassVar[str]
    span: ClassVar[tuple[float, float] | None] = (0.3, 0.8)
    length: ClassVar[Literal["preserve", "pad_or_trim"]] = "preserve"
    #: Accepted parameters and their default values (:data:`REQUIRED` = no default).
    defaults: ClassVar[Mapping[str, Any]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        where = f"distortion class {cls.__module__}.{cls.__qualname__}"
        if "name" in cls.__dict__:
            validate_distortion_name(cls.__dict__["name"], where)
        if cls.length not in ("preserve", "pad_or_trim"):
            raise ContractError(f"{where}: length must be 'preserve' or 'pad_or_trim', got {cls.length!r}")
        if cls.span is not None:
            _check_span(cls.span, where)
        if not isinstance(cls.defaults, Mapping) or not all(isinstance(k, str) for k in cls.defaults):
            raise ContractError(f"{where}: 'defaults' must be a mapping of parameter name -> default value")
        clash = sorted(set(cls.defaults) & set(ENTRY_KEYS))
        if clash:
            raise ContractError(f"{where}: parameter name(s) {clash} are reserved for the YAML entry itself")

    def __init__(self, **params: Any):
        cls = type(self)
        unknown = sorted(set(params) - set(cls.defaults))
        if unknown:
            raise ConfigError(
                f"unknown parameter(s) {unknown} for distortion '{_label(cls)}'; accepted: {sorted(cls.defaults) or 'none'}"
            )
        missing = sorted(k for k, v in cls.defaults.items() if v is REQUIRED and k not in params)
        if missing:
            raise ConfigError(f"distortion '{_label(cls)}' needs parameter(s) {missing}")
        self.params: dict[str, Any] = {**cls.defaults, **params}

    def setup(self) -> None:
        """Once per worker process: import optional libraries (:func:`require_backend`), build tables."""

    def apply(self, seg: np.ndarray, ctx: DistortionContext) -> tuple[np.ndarray, dict]:
        """Return ``(processed samples, parameters for the event)`` for the float32 mono segment ``seg``."""
        raise NotImplementedError(f"distortion '{_label(type(self))}' must implement apply()")


def _label(cls: type) -> str:
    return getattr(cls, "name", None) or cls.__qualname__


def _check_span(span: Any, where: str) -> tuple[float, float]:
    ok = (
        isinstance(span, (list, tuple))
        and len(span) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in span)
        and 0.0 < span[0] <= span[1] <= 1.0
    )
    if not ok:
        raise ContractError(f"{where}: a span is [lo, hi] with 0 < lo <= hi <= 1 (ratios of the clip), got {span!r}")
    return float(span[0]), float(span[1])


def match_length(out: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad or trim ``out`` to exactly ``n`` samples."""
    if len(out) < n:
        out = np.pad(out, (0, n - len(out)))
    return out[:n]


def jsonable(value: Any) -> Any:
    """``value`` with numpy scalars/arrays and tuples turned into plain JSON types (recursively)."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


# -- placement ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Span:
    """Where a noise slice goes.

    ``start_sec`` / ``end_sec`` delimit the event inside the speech clip;
    ``src_offset`` / ``src_len`` are the slice of the noise array handed to
    ``place`` (in samples at the run's sample rate). The slice is mixed in from
    sample ``int(start_sec * sr)`` on, so ``end_sec`` must equal ``start_sec +
    src_len / sr`` up to a millisecond.
    """

    start_sec: float
    end_sec: float
    src_offset: int
    src_len: int


@runtime_checkable
class Placement(Protocol):
    """Decides where a noise clip is mixed into a speech clip (and which part of it)."""

    def place(self, speech_dur: float, noise: np.ndarray, sr: int, rng: random.Random) -> Span:
        """``speech_dur`` seconds of speech, the mono float32 ``noise`` at ``sr``; draw only from ``rng``."""
        ...


def time_bounds(
    audio_dur: float,
    kind: str,
    lo: float,
    hi: float,
    rng: random.Random,
    min_span: float = MIN_SPAN_SEC,
) -> tuple[float, float]:
    """Pick ``(start, end)`` seconds of a window inside a clip of ``audio_dur`` seconds.

    ``kind="ratio"`` draws the duration from ``[lo, hi] * audio_dur``,
    ``"absolute"`` from ``[min(lo, D), min(hi, D)]``. A window at least as long
    as the clip is the whole clip and consumes **no** draw; every other case
    consumes exactly two ``uniform`` draws (duration, then start), also when
    ``lo == hi``. Both are part of the released data's random stream and must
    stay as they are.
    """
    if kind == "ratio":
        min_dur, max_dur = audio_dur * lo, audio_dur * hi
    elif kind == "absolute":
        min_dur, max_dur = min(lo, audio_dur), min(hi, audio_dur)
    else:
        raise ValueError(f"time_bounds kind must be 'ratio' or 'absolute', got {kind!r}")
    if min_dur >= audio_dur:
        return 0.0, audio_dur
    min_dur = max(min_span, min_dur)
    max_dur = max(min_dur, max_dur)
    slice_dur = rng.uniform(min_dur, max_dur)
    start = rng.uniform(0.0, max(0.0, audio_dur - slice_dur))
    return round(start, 3), round(start + slice_dur, 3)


# -- building plug-ins from YAML entries ----------------------------------------------------


def _accepted_keys(cls: type) -> tuple[set[str] | None, set[str]]:
    """``(accepted, required)`` constructor keywords of ``cls``; ``accepted`` is ``None`` when anything goes."""
    defaults = getattr(cls, "defaults", None)
    try:
        params = list(inspect.signature(cls).parameters.values())
    except (TypeError, ValueError):
        return None, set()
    named = [p for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    var_kw = any(p.kind is p.VAR_KEYWORD for p in params)
    required = {p.name for p in named if p.default is p.empty}
    accepted = {p.name for p in named}
    if var_kw:
        if isinstance(defaults, Mapping):
            accepted |= set(defaults)
            required |= {k for k, v in defaults.items() if v is REQUIRED}
        else:
            return None, required
    return accepted, required


def _instantiate(registry: Any, entry: Any, where: str, reserved: Sequence[str]) -> tuple[Any, dict[str, Any]]:
    """Resolve ``entry['use']`` in ``registry`` and construct it from the remaining keys."""
    kind = registry.kind
    if isinstance(entry, str):
        entry = {"use": entry}
    if not isinstance(entry, Mapping):
        raise ConfigError(f"expected a mapping such as {{use: <{kind}>, ...parameters}}, got {type(entry).__name__}", path=where)
    if "use" not in entry:
        hint = ""
        if "name" in entry:
            hint = (
                f" (found 'name: {entry['name']}': a {kind} is selected with 'use:', exactly like every other "
                "plug-in slot; the label written into the data comes from the class)"
            )
        raise ConfigError(f"missing required key 'use'{hint}", path=where)
    use = entry["use"]
    if not isinstance(use, str) or not use:
        raise ConfigError(f"use must be a registry spec string, got {use!r}", path=f"{where}.use")
    try:
        cls = registry.get(use)
    except RegistryError as exc:
        raise ConfigError(str(exc), path=f"{where}.use") from exc
    if not isinstance(cls, type):
        raise ConfigError(f"use: {use} resolves to {cls!r}, which is not a class", path=f"{where}.use")
    params = {k: v for k, v in entry.items() if k not in reserved}
    bad = sorted(k for k in params if not isinstance(k, str))
    if bad:
        raise ConfigError(f"parameter names must be strings, got {bad}", path=where)
    accepted, required = _accepted_keys(cls)
    if accepted is not None:
        unknown = sorted(set(params) - accepted)
        if unknown:
            raise ConfigError(
                f"unknown key(s) {unknown} for {kind} '{use}'; accepted: {sorted(accepted) or 'none'}", path=where
            )
    missing = sorted(required - set(params))
    if missing:
        raise ConfigError(f"missing required key(s) {missing} for {kind} '{use}'", path=where)
    try:
        return cls(**params), params
    except ConfigError as exc:
        if exc.path:
            raise
        raise ConfigError(str(exc), path=where) from exc
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"cannot construct {kind} '{use}': {exc}", path=where) from exc


def build_distortion(entry: Any, where: str = "distortion.subtypes[]") -> Distortion:
    """One enabled distortion from its YAML entry (``{use: ..., span_ratio: ..., **parameters}`` or a bare name)."""
    obj, _ = _instantiate(DISTORTIONS, entry, where, ENTRY_KEYS)
    if not isinstance(obj, Distortion):
        raise ConfigError(f"{type(obj).__module__}.{type(obj).__qualname__} is not a Distortion subclass", path=f"{where}.use")
    cls = type(obj)
    try:
        validate_distortion_name(getattr(cls, "name", None), f"distortion class {cls.__module__}.{cls.__qualname__}")
    except ContractError as exc:
        raise ConfigError(str(exc), path=f"{where}.use") from exc
    if isinstance(entry, Mapping) and "span_ratio" in entry:
        ratio = entry["span_ratio"]
        if ratio is None:
            obj.span = None  # type: ignore[misc]
        else:
            try:
                obj.span = _check_span(ratio, "span_ratio")  # type: ignore[misc]
            except ContractError as exc:
                raise ConfigError(str(exc), path=f"{where}.span_ratio") from exc
    return obj


def build_distortions(entries: Any, where: str = "distortion.subtypes") -> list[Distortion]:
    """The enabled distortions, in YAML order; their names must be unique."""
    if not isinstance(entries, list) or not entries:
        raise ConfigError("expected a non-empty list of distortion entries", path=where)
    out: list[Distortion] = []
    seen: dict[str, int] = {}
    for i, entry in enumerate(entries):
        obj = build_distortion(entry, f"{where}[{i}]")
        if obj.name in seen:
            raise ConfigError(
                f"distortion name '{obj.name}' is enabled twice (entries {seen[obj.name]} and {i}); a name is the "
                "label written into the data, so it must be unique. Give the second class another 'name'.",
                path=f"{where}[{i}]",
            )
        seen[obj.name] = i
        out.append(obj)
    return out


def build_placement(entry: Any, where: str = "noise.placement") -> Any:
    """The placement named by ``noise.placement`` (``{use: ..., **parameters}``)."""
    obj, _ = _instantiate(PLACEMENTS, entry, where, ("use",))
    if not callable(getattr(obj, "place", None)):
        raise ConfigError(
            f"{type(obj).__module__}.{type(obj).__qualname__} has no place(speech_dur, noise, sr, rng) method",
            path=f"{where}.use",
        )
    return obj


def describe_class(cls: type) -> dict[str, Any]:
    """Name, default span, length rule and parameters of a registered class (for ``datagen inject list``)."""
    accepted, required = _accepted_keys(cls)
    defaults = getattr(cls, "defaults", None)
    params: dict[str, Any] = {}
    if accepted is not None:
        sig = inspect.signature(cls).parameters
        for key in accepted:
            if key in sig:  # an explicit keyword argument of __init__
                params[key] = "REQUIRED" if sig[key].default is sig[key].empty else sig[key].default
        if isinstance(defaults, Mapping):  # parameters taken through **params
            params.update({k: ("REQUIRED" if v is REQUIRED else v) for k, v in defaults.items() if k in accepted})
        params = {k: params[k] for k in sorted(params, key=lambda k: list(sig).index(k) if k in sig else len(sig))}
    doc = (inspect.getdoc(cls) or "").strip().splitlines()
    return {
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "name": getattr(cls, "name", None),
        "span": getattr(cls, "span", None),
        "length": getattr(cls, "length", None),
        "params": params,
        "required": sorted(required),
        "doc": doc[0] if doc else "",
    }
