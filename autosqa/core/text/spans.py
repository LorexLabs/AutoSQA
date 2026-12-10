"""Time spans in prose: find them, remove them, check them against a clip's events.

A description may quote event times ("a dog bark between 6.3 and 10.3 seconds");
it may not quote anything else that is a number. Three helpers follow from that:

:func:`stated_spans`
    The ``(start, end)`` pairs a text states: ``6.3 to 10.3 seconds``,
    ``between 2.6 and 5.5 seconds``, ``0.7-1.8 s``, ``from 3 until 4 sec``.
:func:`span_supported`
    Whether a stated span is backed by the clip's events: it matches one event
    within ``tol`` seconds, or it is the union of two events that overlap or
    nearly touch (a text that summarises ``[0.7, 1.6]`` and ``[1.2, 1.8]`` as
    "between 0.7 and 1.8 seconds" tells the truth about one audible stretch).
:func:`strip_time_expressions`
    The text with every time expression blanked out, so that a leak detector can
    look for the numbers that remain.

:func:`split_sentences` splits on ``. ! ?`` but never between two digits: a
period followed by a digit is a decimal point ("between 5.1 and 14.9 seconds"
is one sentence).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from autosqa.core.errors import ContractError

__all__ = [
    "DEFAULT_TOLERANCE",
    "DEFAULT_UNION_GAP",
    "event_spans",
    "span_supported",
    "split_sentences",
    "stated_spans",
    "strip_time_expressions",
    "unsupported_spans",
]

#: A stated boundary may differ from the event's by this much (the describer rounds to 0.1 s).
DEFAULT_TOLERANCE = 0.15
#: Two events farther apart than this are never summarised as one span.
DEFAULT_UNION_GAP = 0.5

_NUM = r"\d+(?:\.\d+)?"
_UNIT = r"(?:seconds?|secs?|s)\b"
#: "<a> to|-|and|until <b> seconds": the one span shape the describer writes.
_SPAN_RE = re.compile(rf"({_NUM})\s*(?:to|-|–|and|until)\s*({_NUM})\s*{_UNIT}", re.IGNORECASE)
#: Everything that is a time expression, most specific first: "[6.7, 7.4]", "6.7 to 7.4 seconds", "0.6 s",
#: "the 8-second mark".
_TIME_PATTERNS = (
    re.compile(rf"\[\s*{_NUM}\s*,\s*{_NUM}\s*\]"),
    re.compile(rf"\b{_NUM}\s*(?:to|-|–|and|until)\s*{_NUM}\s*{_UNIT}", re.IGNORECASE),
    re.compile(rf"\b{_NUM}[-\s]*{_UNIT}", re.IGNORECASE),
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])(?![0-9])")


def stated_spans(text: str | None) -> list[tuple[float, float]]:
    """Every ``(start, end)`` pair the text states, in text order."""
    return [(float(a), float(b)) for a, b in _SPAN_RE.findall(text or "")]


def strip_time_expressions(text: str | None) -> str:
    """``text`` with every time expression replaced by a space."""
    out = text or ""
    for pattern in _TIME_PATTERNS:
        out = pattern.sub(" ", out)
    return out


def split_sentences(text: str | None) -> list[str]:
    """The sentences of ``text`` (each keeps its trailing whitespace); decimal points do not split."""
    return [s for s in _SENTENCE_SPLIT.split(text or "") if s.strip()]


def event_spans(events: Iterable[Mapping[str, Any]] | None, *, where: str = "record") -> list[tuple[float, float]]:
    """``(start, end)`` of every event; an event without numeric ``start``/``end`` is a contract error."""
    spans: list[tuple[float, float]] = []
    for i, ev in enumerate(events or ()):
        try:
            start, end = ev["start"], ev["end"]
        except (KeyError, TypeError):
            raise ContractError(f"{where}: event #{i} lacks 'start'/'end' ({ev!r})") from None
        if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            raise ContractError(f"{where}: event #{i} has non-numeric 'start'/'end' ({start!r}, {end!r})")
        spans.append((float(start), float(end)))
    return spans


def span_supported(
    said: tuple[float, float],
    events: Sequence[tuple[float, float]],
    *,
    tol: float = DEFAULT_TOLERANCE,
    union_gap: float = DEFAULT_UNION_GAP,
) -> bool:
    """Is the stated span one event, or the union of two events that overlap or nearly touch?"""
    a, b = said
    for p, q in events:
        if abs(a - p) < tol and abs(b - q) < tol:
            return True
    for p1, q1 in events:
        for p2, q2 in events:
            if (p1, q1) == (p2, q2):
                continue
            if min(q1, q2) + union_gap < max(p1, p2):  # disjoint and far apart
                continue
            if abs(a - min(p1, p2)) < tol and abs(b - max(q1, q2)) < tol:
                return True
    return False


def unsupported_spans(
    text: str | None,
    events: Sequence[tuple[float, float]],
    *,
    tol: float = DEFAULT_TOLERANCE,
    union_gap: float = DEFAULT_UNION_GAP,
) -> list[tuple[float, float]]:
    """The stated spans of ``text`` that no event supports."""
    return [s for s in stated_spans(text) if not span_supported(s, events, tol=tol, union_gap=union_gap)]
