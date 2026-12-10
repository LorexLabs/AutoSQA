"""Event records: time-range parsing, derived fields and the ``frame`` line parser.

An *event* is one injected noise or distortion: a dict with a ``type``
(``"Noise"`` / ``"Distortion"``), a time span and whatever the injector recorded
(label fields, SNR, synthesis parameters). Two spellings of the span are
accepted: numeric ``start`` / ``end`` seconds, or the string ``time`` of the form
``"[start, end]"`` that records of the first AutoSQA builds carry. :func:`event_fields` normalises
either into the flat dict that event-line templates are rendered from.

The ``frame`` parser registered in ``EVENT_PARSERS`` recognises the frame of a
stage-1 target line, ``<Type> (<start>s–<end>s): <label>``, with or without a
trailing ``, SNR x dB``. Here it only backs the round-trip check that every
target template must pass at load time; the full prediction parser arrives with
the evaluation phase.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.core.registry import EVENT_PARSERS

__all__ = ["FRAME_PATTERN", "FrameParser", "event_fields", "parse_time_range"]

#: Frame of a target line. ``label`` is lazy so that a trailing ``, SNR x dB``
#: is peeled off it; a label containing a comma survives because only that tail
#: shape is stripped, anything else stays part of the label.
FRAME_PATTERN = re.compile(
    r"^(?P<type>[^(]+) \((?P<start>[\d.]+)s–(?P<end>[\d.]+)s\): (?P<label>.+?)(?P<tail>, SNR .*)?$"
)


def parse_time_range(time_str: Any) -> tuple[float, float] | None:
    """Parse a ``"[start, end]"`` span string; ``None`` when it is not one.

    The string is evaluated as a Python literal
    and accepted when it is a two-element list or tuple. Anything that is not a
    string, does not parse, or has another shape yields ``None``.
    """
    if not isinstance(time_str, str):
        return None
    try:
        parsed = ast.literal_eval(time_str)
    except (ValueError, SyntaxError):
        return None
    if isinstance(parsed, (list, tuple)) and len(parsed) == 2:
        return float(parsed[0]), float(parsed[1])
    return None


def event_fields(
    event: Mapping[str, Any],
    *,
    label_field: str | None = None,
    event_type: str | None = None,
) -> dict[str, Any]:
    """The flat field dict an event line is rendered from.

    Every key of ``event`` is copied, then four are set or derived:

    * ``start`` / ``end`` — floats, from numeric ``start``/``end`` when present,
      else parsed from the ``time`` string with :func:`parse_time_range`;
    * ``type`` — ``event_type`` when given (the dimension owns the prefix word),
      else the event's own ``type``;
    * ``label`` — the value of ``label_field`` (the injector writes ``label``;
      records with another schema may name another field), or the event's own
      ``label`` when no field is named.

    An event with neither a numeric span nor a parsable ``time`` is a contract
    violation and raises :class:`ContractError` (rather than printing the raw
    string in its place).
    """
    fields: dict[str, Any] = dict(event)
    start, end = event.get("start"), event.get("end")
    if start is None or end is None:
        span = parse_time_range(event.get("time"))
        if span is None:
            raise ContractError(
                f"event has neither numeric 'start'/'end' nor a parsable 'time' of the form "
                f"'[start, end]': {dict(event)!r}"
            )
        start, end = span
    try:
        fields["start"], fields["end"] = float(start), float(end)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"event span is not numeric: start={start!r} end={end!r}") from exc
    fields["type"] = event_type if event_type is not None else event.get("type")
    fields["label"] = event.get(label_field) if label_field else event.get("label")
    return fields


@EVENT_PARSERS.register("frame")
class FrameParser:
    """Recognise the frame of a target line and return its four parts.

    ``parse_line`` returns ``(type, start, end, label)`` or ``None`` when the line
    does not have the frame. A trailing ``, SNR x dB`` is stripped from the label.
    """

    name = "frame"
    pattern = FRAME_PATTERN

    @classmethod
    def parse_line(cls, line: str) -> tuple[str, float, float, str] | None:
        match = cls.pattern.match(line)
        if match is None:
            return None
        return (
            match.group("type"),
            float(match.group("start")),
            float(match.group("end")),
            match.group("label"),
        )
