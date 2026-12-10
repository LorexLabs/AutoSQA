"""Reading answers: from the text of a stage-1 answer (or an extracted field) to a value the metrics compare.

One reader per dimension kind; every rule comes from the dimension's declaration.

``scalar``
    The first number in the text that lies inside ``eval.parse_range`` (default
    ``params.range``). A model sometimes writes a sentence instead of a bare
    number; the first in-range number is taken and an answer without one is
    *unparsed* (dropped from the correlations, counted in the parse rate). A
    reference answer must be a plain number.
``categorical``
    The label whose ``params.target`` text the answer equals, ignoring case and
    surrounding white space; anything else is unparsed (and scored wrong). The
    ``absent`` text reads as "no label".
``event``
    Every line of the answer that the dimension's event parser accepts and whose
    type is the dimension's ``event_type``, in order. ``eval.parser: auto`` (the
    default) builds the parser from the dimension's own ``target.line``, so an
    answer is read exactly in the frame the model was trained to write; another
    value names a parser in ``EVENT_PARSERS`` (``frame``, ``pkg.mod:Parser``,
    ``./file.py:Parser``): any object with ``parse_line(line) -> (type, start,
    end, label) | None``. An answer with no such line is "no event"; it is
    *unparsed* unless it is the dimension's ``target.absent`` sentence.
``text``
    The stripped text.

Labels are compared ignoring case and surrounding white space
(:func:`same_label`); no aliases are folded.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from autosqa.core.errors import ConfigError, ContractError, RegistryError
from autosqa.core.registry import EVENT_PARSERS
from autosqa.dimensions import DimensionSpec, kind_of
from autosqa.dimensions.formatters import parse_template
from autosqa.dimensions.kinds import CategoricalKind, EventKind, ScalarKind, TextKind

__all__ = [
    "NUMBER",
    "Event",
    "EventAnswer",
    "TemplateParser",
    "answer_text",
    "eval_kind",
    "event_parser",
    "first_number",
    "label_of",
    "parse_events",
    "parse_range",
    "same_label",
]

#: A complete decimal number as answers write it, including leading decimals
#: and scientific notation. The boundaries keep us from reading one fragment of
#: a malformed larger token (``1e`` or ``1.2.3``); a full stop that ends a
#: sentence (``It is 4.5.``) is not part of the number and does not hide it.
_NUM_GROUP = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
NUMBER = re.compile(rf"(?<![\w.]){_NUM_GROUP}(?!\w|\.\d)")


def answer_text(content: Any) -> str:
    """The text of a chat message's ``content``: a string, or the ``text`` parts of a list, joined."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text") or "" for part in content if isinstance(part, Mapping))
    raise ContractError(f"message content is neither a string nor a list of parts: {content!r}")


def eval_kind(spec: DimensionSpec) -> str:
    """Which reader and metric block a dimension gets: its built-in kind or the built-in kind it subclasses."""
    kind = kind_of(spec)
    for cls, name in ((ScalarKind, "scalar"), (CategoricalKind, "categorical"), (EventKind, "event"), (TextKind, "text")):
        if isinstance(kind, cls):
            return name
    raise ConfigError(
        f"dimension '{spec.name}': kind {spec.kind!r} has no evaluation; a kind is evaluated when it is or "
        "subclasses one of the built-in kinds (scalar, categorical, event, text)"
    )


# -- scalar ------------------------------------------------------------------------------


def parse_range(spec: DimensionSpec) -> tuple[float, float]:
    """``eval.parse_range`` of a scalar dimension, else its ``params.range``."""
    lo, hi = spec.eval.get("parse_range", spec.params["range"])
    return float(lo), float(hi)


def first_number(text: str | None, lo: float, hi: float) -> float | None:
    """The first number of ``text`` inside ``[lo, hi]``; ``None`` when there is none."""
    for token in NUMBER.findall(text or ""):
        value = float(token)
        if math.isfinite(value) and lo <= value <= hi:
            return value
    return None


# -- categorical -------------------------------------------------------------------------


def same_label(a: str | None, b: str | None) -> bool:
    """Equal labels: both present and equal ignoring case and surrounding white space."""
    return a is not None and b is not None and a.strip().casefold() == b.strip().casefold()


def label_of(text: str | None, spec: DimensionSpec) -> str | None:
    """The label of a categorical answer: the label whose target text it is, else ``None``."""
    said = (text or "").strip().casefold()
    for label, target in spec.params["target"].items():
        if said == target.strip().casefold():
            return label
    return None


# -- event -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    start: float
    end: float
    label: str


@dataclass(frozen=True)
class EventAnswer:
    """The events an answer states, in order; ``unparsed``: neither an event line nor the absent sentence."""

    events: tuple[Event, ...]
    unparsed: bool = False

    @property
    def present(self) -> bool:
        return bool(self.events)

    @property
    def first(self) -> Event | None:
        return self.events[0] if self.events else None


class TemplateParser:
    """Reads lines written in a target line template (``{type} ({start:.1f}s–{end:.1f}s): {label}, ...``).

    Literal text must match (ignoring case), ``{start}`` / ``{end}`` are numbers,
    ``{type}`` is the dimension's event type, ``{label}`` is the longest text that
    lets the rest of the line match, and any other placeholder is any non-empty
    text. A placeholder written twice must repeat the same text.
    """

    def __init__(self, line: str, event_type: str):
        parts: list[str] = []
        seen: set[str] = set()
        groups: dict[str, str] = {}
        others = 0
        for tok in parse_template(line, where="target line"):
            if tok[0] == "lit":
                parts.append(re.escape(tok[1]))
                continue
            name = tok[1]
            if name in seen:
                parts.append(f"(?P={groups[name]})")
                continue
            if name == "type":
                group = "type"
                parts.append(f"(?P<{group}>{re.escape(event_type)})")
            elif name in ("start", "end"):
                group = name
                parts.append(f"(?P<{group}>{_NUM_GROUP})")
            elif name == "label":
                group = "label"
                parts.append(f"(?P<{group}>.+)")
            else:
                others += 1
                group = f"extra_{others}"
                parts.append(f"(?P<{group}>.+?)")
            groups[name] = group
            seen.add(name)
        missing = {"start", "end", "label"} - seen
        if missing:
            raise ConfigError(f"target line {line!r} has no placeholder for {sorted(missing)}; it cannot be read back")
        self.event_type = event_type
        self.pattern = re.compile("^" + "".join(parts) + "$", re.IGNORECASE)

    def parse_line(self, line: str) -> tuple[str, float, float, str] | None:
        m = self.pattern.match(line)
        if m is None:
            return None
        typ = m.group("type") if "type" in self.pattern.groupindex else self.event_type
        return typ, float(m.group("start")), float(m.group("end")), m.group("label").strip()


def event_parser(spec: DimensionSpec) -> Any:
    """The parser of an event dimension: ``auto`` (its target template, or ``frame`` without one) or a registry spec."""
    name = spec.eval.get("parser", "auto")
    target = spec.params["target"]
    if name == "auto":
        if target.get("line"):
            return TemplateParser(target["line"], spec.params["event_type"])
        name = "frame"
    if not isinstance(name, str) or not name.strip():
        raise ConfigError(f"dimension '{spec.name}': eval.parser must be 'auto' or a parser spec, got {name!r}")
    try:
        parser = EVENT_PARSERS.get(name)
    except RegistryError as exc:
        raise ConfigError(f"dimension '{spec.name}': eval.parser {name!r} cannot be resolved: {exc}") from None
    if not callable(getattr(parser, "parse_line", None)):
        raise ConfigError(f"dimension '{spec.name}': eval.parser {name!r} has no parse_line(line) method")
    return parser


def parse_events(text: str | None, spec: DimensionSpec, parser: Any) -> EventAnswer:
    """The events of ``spec``'s type that ``text`` states, read line by line with ``parser``."""
    event_type = spec.params["event_type"].casefold()
    events = []
    invalid = False
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parsed = parser.parse_line(line)
        if parsed is None:
            continue
        if not isinstance(parsed, (tuple, list)) or len(parsed) != 4:
            raise ContractError(
                f"dimension '{spec.name}': event parser returned {parsed!r}, expected "
                "(type, start, end, label) or None"
            )
        typ, start, end, label = parsed
        if not isinstance(typ, str):
            raise ContractError(f"dimension '{spec.name}': event parser returned a non-string type: {typ!r}")
        if typ.strip().casefold() != event_type:
            continue
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or not math.isfinite(float(start))
            or not math.isfinite(float(end))
            or float(start) < 0
            or float(end) < float(start)  # a span may round to zero length (IoU 0)
            or not isinstance(label, str)
            or not label.strip()
        ):
            invalid = True
            continue
        events.append(Event(float(start), float(end), label.strip()))
    if events:
        return EventAnswer(tuple(events), unparsed=invalid)
    absent = spec.params["target"]["absent"].strip().casefold()
    return EventAnswer((), unparsed=invalid or (text or "").strip().casefold() != absent)
