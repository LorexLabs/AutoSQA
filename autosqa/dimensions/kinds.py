"""Dimension kinds: the Python half of a dimension declaration.

A kind knows how to validate a declaration's ``params``, how a value is stored
in a dataset record, how it is written as a stage-1 (or stage-2) assistant
target, how it is shown in the describer's ``[Data]`` block and which JSON
schema fragment the faithfulness extractor asks for. Four are built in and
registered in ``autosqa.core.registry.KINDS``:

``scalar``
    A number on a fixed range (NISQA scores on 1–5, STOI on 0–1). The target is
    the value clamped to the range and printed with ``decimals`` places.
``categorical``
    One label out of a closed list (speaker gender). The target is the text
    declared for that label.
``event``
    A list of time-stamped events of one type (noise or distortion). The target
    is one line per event, rendered by a formatter from ``FORMATTERS``, or the
    ``absent`` sentence when there is none.
``text``
    Free text written by the describer (the stage-2 description).

A new kind is a class with the same methods, registered under its own name;
plugins add one with ``@KINDS.register("mykind")``. A declaration names its
kind with any registry spelling (``mykind``, ``pkg.mod:MyKind``,
``./file.py:MyKind``); the loader resolves it once and stores the instance on
the spec (``spec.resolved``), and :func:`kind_of` hands it back without
another registry lookup.

Missing values
--------------
A missing value is never replaced by a neutral default. Kinds raise :class:`~autosqa.dimensions.spec.MissingValue`
instead; the data builder counts those and applies ``--max-missing``. A value of
the wrong shape (a non-numeric score, a label outside the list, an event
without a span) is not "missing" but a broken record and raises
:class:`~autosqa.core.errors.ContractError`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from autosqa.core.errors import ConfigError, ContractError, RegistryError
from autosqa.core.registry import EVENT_PARSERS, FORMATTERS, KINDS
from autosqa.dimensions.events import event_fields  # importing it registers the frame parser
from autosqa.dimensions.formatters import (  # and the built-in formatters
    needs_line,
    parse_template,
    render_line,
)
from autosqa.dimensions.label_space import validate_label_space_config
from autosqa.dimensions.spec import DimensionSpec, MissingValue, is_missing

__all__ = [
    "CategoricalKind",
    "EventKind",
    "Kind",
    "ScalarKind",
    "TextKind",
    "get_kind",
    "kind_of",
    "stage_targets",
    "target_for",
]

DIRECTIONS = ("higher_is_better", "lower_is_better")

#: Fields of the synthetic event every target template must round-trip at load time.
ROUNDTRIP_EVENT: dict[str, Any] = {"start": 1.2, "end": 3.4, "label": "Xyz", "snr": 5.0}


def config_error(message: str, path: str) -> ConfigError:
    """A :class:`ConfigError` whose bare message survives re-prefixing by the loader."""
    exc = ConfigError(message, path=path)
    exc.message = message  # type: ignore[attr-defined]
    return exc


class Kind:
    """Base class of every dimension kind. Subclasses set ``name`` and override the hooks."""

    name: ClassVar[str] = ""
    #: Keys a declaration may put under ``eval:`` for this kind.
    eval_keys: ClassVar[frozenset[str]] = frozenset({"extra"})
    #: Keys a declaration may put under ``params:``; ``None`` disables the check.
    param_keys: ClassVar[frozenset[str] | None] = None
    #: Keys that must be present under ``params:``.
    required_params: ClassVar[frozenset[str]] = frozenset()

    # -- declaration -------------------------------------------------------------

    def validate(self, spec: DimensionSpec) -> None:
        """Check ``spec.params`` and ``spec.eval``; raise :class:`ConfigError` with a relative path."""
        params = spec.params
        if not isinstance(params, Mapping):
            raise config_error("params must be a mapping", "params")
        missing = sorted(self.required_params - set(params))
        if missing:
            raise config_error(f"{self.name} dimension needs params {missing}", "params")
        if self.param_keys is not None:
            allowed = self.param_keys | {"scale"}
            unknown = sorted(set(params) - allowed)
            if unknown:
                raise config_error(
                    f"unknown params for a {self.name} dimension: {unknown}; allowed: {sorted(allowed)}",
                    "params",
                )
        # Every kind may carry a `scale` sentence (what the value means); it feeds the
        # `{scales}` list of the system prompt. Scalar dimensions require it.
        if "scale" in params and (not isinstance(params["scale"], str) or not params["scale"].strip()):
            raise config_error("scale must be a non-empty sentence describing the value", "params.scale")
        if not isinstance(spec.eval, Mapping):
            raise config_error("eval must be a mapping", "eval")
        unknown_eval = sorted(set(spec.eval) - self.eval_keys)
        if unknown_eval:
            raise config_error(
                f"unknown eval keys for a {self.name} dimension: {unknown_eval}; allowed: {sorted(self.eval_keys)}",
                "eval",
            )
        if not isinstance(spec.qc, Mapping):
            raise config_error("qc must be a mapping", "qc")

    def resolve(self, spec: DimensionSpec) -> dict[tuple[str, str], Any]:
        """Registry objects this kind needs per record, keyed by ``(registry, spec string)``.

        Called by the loader after :meth:`validate`; the result is stored in
        ``spec.resolved`` so that no registry lookup happens at run time. The
        base kind needs none.
        """
        return {}

    # -- values ------------------------------------------------------------------

    def is_missing(self, value: Any) -> bool:
        """Whether ``value`` counts as absent (``None``, empty string, NaN)."""
        return is_missing(value)

    def value_of(self, record: Mapping[str, Any], spec: DimensionSpec) -> Any:
        """This dimension's value in a dataset record (``record[spec.name]``)."""
        return record.get(spec.name)

    def store(self, value: Any, spec: DimensionSpec) -> Any:
        """The value as written into the dataset record; ``None`` when missing."""
        raise NotImplementedError

    def format_target(self, value: Any, spec: DimensionSpec, *, record: Mapping[str, Any] | None = None) -> str:
        """The assistant text of the training row; raises :class:`MissingValue` when absent."""
        raise NotImplementedError

    def describe_value(self, value: Any, spec: DimensionSpec) -> str:
        """The text substituted for ``{<name>}`` in the ``[Data]`` template."""
        raise NotImplementedError

    def extract_schema(self, spec: DimensionSpec) -> dict[str, Any]:
        """JSON-schema fragment the faithfulness extractor asks the LLM for."""
        raise NotImplementedError


# -- scalar --------------------------------------------------------------------------


@KINDS.register("scalar")
class ScalarKind(Kind):
    """A number on ``range``, printed with ``decimals`` places.

    ``params``: ``range: [lo, hi]``, ``decimals`` (target precision), ``scale``
    (the sentence that defines the scale; rendered into the describer's system
    prompt and the extraction schema), ``direction`` (``higher_is_better`` or
    ``lower_is_better``, for QC and prose), ``store_decimals`` (rounding of the
    stored value; ``null`` keeps the value as produced).

    ``eval``: ``parse_range: [lo, hi]`` — the evaluation reads the first number
    of an answer that lies in this interval (default: ``range``); see
    :mod:`autosqa.eval.answers`.
    """

    name = "scalar"
    param_keys = frozenset({"range", "decimals", "scale", "direction", "store_decimals"})
    required_params = frozenset({"range", "decimals", "scale"})
    eval_keys = frozenset({"parse_range", "extra"})

    def validate(self, spec: DimensionSpec) -> None:
        super().validate(spec)
        p = spec.params
        rng = p["range"]
        if not _is_interval(rng):
            raise config_error("range must be [lo, hi] with two numbers and lo < hi", "params.range")
        if "parse_range" in spec.eval and not _is_interval(spec.eval["parse_range"]):
            raise config_error("parse_range must be [lo, hi] with two numbers and lo < hi", "eval.parse_range")
        if not _is_int(p["decimals"]) or p["decimals"] < 0:
            raise config_error("decimals must be a non-negative integer", "params.decimals")
        if not isinstance(p["scale"], str) or not p["scale"].strip():
            raise config_error("scale must be a non-empty sentence describing the scale", "params.scale")
        direction = p.get("direction", DIRECTIONS[0])
        if direction not in DIRECTIONS:
            raise config_error(f"direction must be one of {list(DIRECTIONS)}, got {direction!r}", "params.direction")
        sd = p.get("store_decimals")
        if sd is not None and (not _is_int(sd) or sd < 0):
            raise config_error("store_decimals must be null or a non-negative integer", "params.store_decimals")

    def store(self, value: Any, spec: DimensionSpec) -> float | None:
        if is_missing(value):
            return None
        number = _as_float(value, spec)
        sd = spec.params.get("store_decimals")
        return round(number, sd) if sd is not None else number

    def format_target(self, value: Any, spec: DimensionSpec, *, record: Mapping[str, Any] | None = None) -> str:
        if is_missing(value):
            raise MissingValue(spec.name)
        lo, hi = (float(x) for x in spec.params["range"])
        number = max(lo, min(hi, _as_float(value, spec)))
        return f"{number:.{spec.params['decimals']}f}"

    def describe_value(self, value: Any, spec: DimensionSpec) -> str:
        if is_missing(value):
            raise MissingValue(spec.name)
        return str(value)

    def extract_schema(self, spec: DimensionSpec) -> dict[str, Any]:
        lo, hi = spec.params["range"]
        return {"type": "number", "minimum": lo, "maximum": hi, "description": spec.params["scale"]}


# -- categorical ---------------------------------------------------------------------


@KINDS.register("categorical")
class CategoricalKind(Kind):
    """One label out of ``labels``; the target is ``target[label]``.

    ``params``: ``labels`` (closed list), ``target`` (label -> assistant text,
    one entry per label), ``allow_missing`` (default false: a missing value
    raises :class:`MissingValue`), ``absent`` (target text when missing and
    allowed), ``describe`` (label -> text shown in the ``[Data]`` block; default
    the label itself), ``describe_absent`` (``[Data]`` text when missing and
    allowed; default ``absent``).
    """

    name = "categorical"
    param_keys = frozenset({"labels", "target", "absent", "allow_missing", "describe", "describe_absent"})
    required_params = frozenset({"labels", "target"})

    def validate(self, spec: DimensionSpec) -> None:
        super().validate(spec)
        p = spec.params
        labels = p["labels"]
        if (
            not isinstance(labels, list)
            or not labels
            or not all(isinstance(x, str) and x.strip() for x in labels)
            or len(set(labels)) != len(labels)
        ):
            raise config_error("labels must be a non-empty list of distinct non-empty strings", "params.labels")
        normal_labels = [x.strip().casefold() for x in labels]
        if len(set(normal_labels)) != len(normal_labels):
            raise config_error("labels must also be distinct ignoring case and surrounding white space", "params.labels")
        target = p["target"]
        if not isinstance(target, Mapping) or not all(isinstance(v, str) and v.strip() for v in target.values()):
            raise config_error("target must map every label to a non-empty target text", "params.target")
        missing = sorted(set(labels) - set(target))
        extra = sorted(set(target) - set(labels))
        if missing or extra:
            raise config_error(
                f"target must cover exactly the labels; missing {missing}, not a label {extra}",
                "params.target",
            )
        aliases: dict[str, str] = {}
        for label in labels:
            for value in (label, target[label]):
                normalized = value.strip().casefold()
                owner = aliases.get(normalized)
                if owner is not None and owner != label:
                    raise config_error(
                        f"labels {owner!r} and {label!r} are ambiguous to evaluation: "
                        f"{value!r} is a label or target text of both after case/white-space normalization",
                        "params.target",
                    )
                aliases[normalized] = label
        allow_missing = p.get("allow_missing", False)
        if not isinstance(allow_missing, bool):
            raise config_error("allow_missing must be true or false", "params.allow_missing")
        absent = p.get("absent")
        if absent is not None and not isinstance(absent, str):
            raise config_error("absent must be a string", "params.absent")
        if allow_missing and (not isinstance(absent, str) or not absent.strip()):
            raise config_error("allow_missing: true needs an 'absent' target text", "params.absent")
        if absent is not None and absent.strip().casefold() in aliases:
            raise config_error("absent must differ from every label and target text", "params.absent")
        describe = p.get("describe")
        if describe is not None:
            if not isinstance(describe, Mapping) or not all(isinstance(v, str) for v in describe.values()):
                raise config_error("describe must map labels to text", "params.describe")
            unknown = sorted(set(describe) - set(labels))
            if unknown:
                raise config_error(f"describe names labels that do not exist: {unknown}", "params.describe")
        describe_absent = p.get("describe_absent")
        if describe_absent is not None and not isinstance(describe_absent, str):
            raise config_error("describe_absent must be a string", "params.describe_absent")

    def _check_label(self, value: Any, spec: DimensionSpec) -> str:
        labels = spec.params["labels"]
        if value not in labels:
            raise ContractError(
                f"dimension '{spec.name}': value {value!r} is not one of its labels {labels}"
            )
        return value

    def store(self, value: Any, spec: DimensionSpec) -> str | None:
        if is_missing(value):
            return None
        return self._check_label(value, spec)

    def format_target(self, value: Any, spec: DimensionSpec, *, record: Mapping[str, Any] | None = None) -> str:
        if is_missing(value):
            if spec.params.get("allow_missing", False):
                return spec.params["absent"]
            raise MissingValue(spec.name)
        return spec.params["target"][self._check_label(value, spec)]

    def describe_value(self, value: Any, spec: DimensionSpec) -> str:
        if is_missing(value):
            if spec.params.get("allow_missing", False):
                return spec.params.get("describe_absent") or spec.params["absent"]
            raise MissingValue(spec.name)
        label = self._check_label(value, spec)
        describe = spec.params.get("describe") or {}
        return describe.get(label, label)

    def extract_schema(self, spec: DimensionSpec) -> dict[str, Any]:
        return {"type": "string", "enum": list(spec.params["labels"])}


# -- event ---------------------------------------------------------------------------


@KINDS.register("event")
class EventKind(Kind):
    """A list of time-stamped events of one type; one target line per event.

    ``params``:

    * ``event_type`` — the ``type`` value of the events this dimension owns and
      the ``{type}`` placeholder of its lines (``Noise``, ``Distortion``);
    * ``label_field`` — the event field that carries the label, exposed as
      ``{label}`` (``label`` for the events the injector writes; records with
      another schema may name another field);
    * ``target`` — ``formatter`` (a ``FORMATTERS`` spec: a registered name,
      ``pkg.mod:fn`` or ``./file.py:fn``; default ``template``), ``line`` (the
      line template, see :mod:`autosqa.dimensions.formatters`; required by the
      formatters marked with ``line_formatter``, such as ``template``, and
      optional for a formatter that composes its line itself) and ``absent``
      (the target when the clip has no event of this type);
    * ``describe`` — ``line`` (the template of one ``[Data]`` line) and an
      optional ``absent`` (text for ``{<name>}`` when there is no event;
      default empty);
    * ``label_space`` — optional; see :mod:`autosqa.dimensions.label_space`.

    At load time the target template is rendered for a synthetic event and
    parsed back with the ``frame`` parser; a template whose lines cannot be
    read back is rejected.
    """

    name = "event"
    param_keys = frozenset({"event_type", "label_field", "target", "describe", "label_space"})
    required_params = frozenset({"event_type", "label_field", "target", "describe"})
    eval_keys = frozenset({"parser", "iou", "type_relation", "collar", "extra"})

    def validate(self, spec: DimensionSpec) -> None:
        super().validate(spec)
        p = spec.params
        if not isinstance(p["event_type"], str) or not p["event_type"].strip():
            raise config_error("event_type must be a non-empty string such as Noise", "params.event_type")
        if not isinstance(p["label_field"], str) or not p["label_field"].strip():
            raise config_error("label_field must name the event field that carries the label", "params.label_field")

        target = p["target"]
        if not isinstance(target, Mapping):
            raise config_error("target must be a mapping with line, absent and optional formatter", "params.target")
        unknown = sorted(set(target) - {"formatter", "line", "absent"})
        if unknown:
            raise config_error(f"unknown target keys: {unknown}", "params.target")
        if not isinstance(target.get("absent"), str) or not target["absent"]:
            raise config_error("target.absent must be a non-empty string", "params.target.absent")
        formatter = self._resolve_formatter(spec)
        line = target.get("line")
        if line is None and needs_line(formatter):
            raise config_error(
                f"target.line is required by formatter {target.get('formatter', 'template')!r}",
                "params.target.line",
            )
        if line is not None:
            if not isinstance(line, str) or not line:
                raise config_error("target.line must be a non-empty string", "params.target.line")
            _check_template(line, "target line", "params.target.line")

        describe = p["describe"]
        if not isinstance(describe, Mapping):
            raise config_error("describe must be a mapping with a line template", "params.describe")
        unknown = sorted(set(describe) - {"line", "absent"})
        if unknown:
            raise config_error(f"unknown describe keys: {unknown}", "params.describe")
        if not isinstance(describe.get("line"), str) or not describe["line"]:
            raise config_error("describe.line must be a non-empty string", "params.describe.line")
        if describe.get("absent") is not None and not isinstance(describe["absent"], str):
            raise config_error("describe.absent must be a string", "params.describe.absent")
        _check_template(describe["line"], "describe line", "params.describe.line")

        if p.get("label_space") is not None:
            validate_label_space_config(p["label_space"])

        self._check_roundtrip(spec)

    def _check_roundtrip(self, spec: DimensionSpec) -> None:
        event_type = spec.params["event_type"]
        fields = dict(ROUNDTRIP_EVENT, type=event_type)
        target = spec.params["target"]
        try:
            line = self._formatter(spec)(fields, target)
        except (MissingValue, ContractError, ConfigError, KeyError) as exc:
            raise config_error(
                f"target line cannot be rendered for a synthetic event {fields}: {exc!r}; "
                f"a target line may only use the placeholders {sorted(fields)}, every event must carry them",
                "params.target.line",
            ) from exc
        parsed = EVENT_PARSERS.get("frame").parse_line(line)
        expected = (event_type, ROUNDTRIP_EVENT["start"], ROUNDTRIP_EVENT["end"], ROUNDTRIP_EVENT["label"])
        if parsed != expected:
            raise config_error(
                f"target line {target.get('line')!r} does not round-trip: rendered {line!r}, "
                f"parsed back {parsed!r}, expected {expected!r}. The line must keep the frame "
                "'{type} ({start:.1f}s–{end:.1f}s): {label}', optionally followed by ', SNR {snr:.1f} dB'",
                "params.target.line",
            )

    def resolve(self, spec: DimensionSpec) -> dict[tuple[str, str], Any]:
        return {("formatter", self._formatter_spec(spec)): self._resolve_formatter(spec)}

    # -- helpers -----------------------------------------------------------------

    @staticmethod
    def _formatter_spec(spec: DimensionSpec) -> str:
        return spec.params["target"].get("formatter", "template")

    def _resolve_formatter(self, spec: DimensionSpec):
        """The formatter callable named by ``target.formatter`` (any registry spelling)."""
        name = self._formatter_spec(spec)
        if not isinstance(name, str) or not name.strip():
            raise config_error(f"target.formatter must be a formatter name or spec, got {name!r}", "params.target.formatter")
        try:
            formatter = FORMATTERS.get(name)
        except RegistryError as exc:
            raise config_error(f"formatter {name!r} cannot be resolved: {exc}", "params.target.formatter") from None
        if not callable(formatter):
            raise config_error(f"formatter {name!r} is not callable: {formatter!r}", "params.target.formatter")
        return formatter

    def _formatter(self, spec: DimensionSpec):
        """The formatter resolved at load time, or resolved now for a hand-built spec."""
        cached = spec.resolved.get(("formatter", self._formatter_spec(spec)))
        return cached if cached is not None else self._resolve_formatter(spec)

    def event_type(self, spec: DimensionSpec) -> str:
        return spec.params["event_type"]

    def fields(self, event: Mapping[str, Any], spec: DimensionSpec) -> dict[str, Any]:
        """The template fields of one event of this dimension."""
        return event_fields(event, label_field=spec.params["label_field"], event_type=self.event_type(spec))

    def select_events(self, record: Mapping[str, Any], spec: DimensionSpec) -> list[dict[str, Any]]:
        """The events of this dimension in ``record``.

        ``record[spec.name]`` when the record keeps them per dimension, else the
        events of the record's shared ``events`` list whose ``type`` equals this
        dimension's ``event_type``, in record order.
        """
        if spec.name in record:
            return list(record[spec.name] or [])
        event_type = self.event_type(spec)
        return [ev for ev in record.get("events") or [] if ev.get("type") == event_type]

    def value_of(self, record: Mapping[str, Any], spec: DimensionSpec) -> list[dict[str, Any]]:
        return self.select_events(record, spec)

    def format_event(self, event: Mapping[str, Any], spec: DimensionSpec) -> str:
        """One target line."""
        return self._formatter(spec)(self.fields(event, spec), spec.params["target"])

    def describe_event(self, event: Mapping[str, Any], spec: DimensionSpec) -> str:
        """One ``[Data]`` line."""
        return render_line(spec.params["describe"]["line"], self.fields(event, spec), where="describe line")

    # -- Kind hooks --------------------------------------------------------------

    def store(self, value: Any, spec: DimensionSpec) -> list[dict[str, Any]]:
        return [dict(ev) for ev in _as_events(value, spec)]

    def format_target(self, value: Any, spec: DimensionSpec, *, record: Mapping[str, Any] | None = None) -> str:
        events = _as_events(value, spec)
        if not events:
            return spec.params["target"]["absent"]
        return "\n".join(self.format_event(ev, spec) for ev in events)

    def describe_value(self, value: Any, spec: DimensionSpec) -> str:
        events = _as_events(value, spec)
        if not events:
            return spec.params["describe"].get("absent") or ""
        return "\n".join(self.describe_event(ev, spec) for ev in events)

    def extract_schema(self, spec: DimensionSpec) -> dict[str, Any]:
        return {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "label": {"type": "string"},
                },
                "required": ["start", "end", "label"],
            },
        }


# -- text ----------------------------------------------------------------------------


@KINDS.register("text")
class TextKind(Kind):
    """Free text; the target is the stripped text, empty text is missing."""

    name = "text"
    param_keys = frozenset()

    def store(self, value: Any, spec: DimensionSpec) -> str | None:
        if is_missing(value):
            return None
        return str(value).strip()

    def format_target(self, value: Any, spec: DimensionSpec, *, record: Mapping[str, Any] | None = None) -> str:
        if is_missing(value):
            raise MissingValue(spec.name)
        return str(value).strip()

    def describe_value(self, value: Any, spec: DimensionSpec) -> str:
        raise ConfigError(f"text dimension '{spec.name}' cannot be shown in the [Data] block")

    def extract_schema(self, spec: DimensionSpec) -> dict[str, Any]:
        return {"type": "string"}


# -- module-level helpers ------------------------------------------------------------


def get_kind(name: str) -> Kind:
    """The kind for a registry spec (any spelling); registered classes are instantiated.

    For direct API use. Code that holds a loaded :class:`DimensionSpec` should
    call :func:`kind_of`, which reuses the instance resolved at load time.
    """
    obj = KINDS.get(name)
    return obj() if isinstance(obj, type) else obj


def kind_of(spec: DimensionSpec) -> Kind:
    """The kind instance of ``spec``: the one resolved by the loader, else looked up now."""
    kind = spec.resolved.get(("kind", spec.kind))
    return kind if kind is not None else get_kind(spec.kind)


def target_for(record: Mapping[str, Any], spec: DimensionSpec) -> str:
    """The assistant target of ``spec`` for ``record``."""
    kind = kind_of(spec)
    return kind.format_target(kind.value_of(record, spec), spec, record=record)


def stage_targets(record: Mapping[str, Any], dims: Sequence[DimensionSpec], *, stage: int = 1) -> dict[str, str]:
    """``task_id -> target`` for every dimension of ``stage``, in declaration order.

    Raises :class:`MissingValue` for the first dimension without a value; callers
    that tolerate gaps call :func:`target_for` per dimension.
    """
    return {spec.task_id: target_for(record, spec) for spec in dims if spec.stage == stage}


def _check_template(line: str, where: str, path: str) -> None:
    """Reject a malformed line template with the dotted path of the key that holds it."""
    try:
        parse_template(line, where=where)
    except ConfigError as exc:
        raise config_error(str(exc), path) from None


def _is_number(x: Any) -> bool:
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return False
    try:
        return math.isfinite(float(x))
    except OverflowError:
        return False


def _is_interval(x: Any) -> bool:
    """``[lo, hi]``: two numbers with ``lo < hi``."""
    return (
        isinstance(x, (list, tuple)) and len(x) == 2 and all(_is_number(v) for v in x) and float(x[0]) < float(x[1])
    )


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _as_float(value: Any, spec: DimensionSpec) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"dimension '{spec.name}': value {value!r} is not a number") from exc


def _as_events(value: Any, spec: DimensionSpec) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if isinstance(value, Mapping) or not isinstance(value, Sequence) or isinstance(value, str):
        raise ContractError(f"dimension '{spec.name}': expected a list of event dicts, got {type(value).__name__}")
    for ev in value:
        if not isinstance(ev, Mapping):
            raise ContractError(f"dimension '{spec.name}': event is not a mapping: {ev!r}")
    return list(value)
