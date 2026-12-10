"""Leak detection: numbers and metric names a description was told to paraphrase.

The describer sees scores and measurement names in its ``[Data]`` block and is
asked to turn them into prose ("slightly muffled"), quoting nothing but event
times. A *leak* is a description that quotes them anyway: ``STOI``, ``SNR``,
``dB``, ``4/5``, ``20 %``, ``3.8``.

Which words are metric names depends on the dimensions a dataset declares, so
the detector is **generated from the declarations** (:func:`generated_patterns`)
instead of being a fixed table. It is generated from what the describer is
**shown** -- the ``[Data]`` block: a dimension's ``display``, its ``params.scale``,
an event dimension's ``describe.line`` and the scalar sources. The stage-1 answer
text (``params.target``) is never shown to the describer and never read here, so
editing it changes the training rows only.

``metric:<token>`` -- a whole-word, case-insensitive match of
    * an acronym (two or more capitals, ``STOI``, ``SNR``) in a dimension's
      ``display``, its ``params.scale`` text, or the literal text of an event
      dimension's ``describe.line``;
    * a field an event line prints besides ``type/start/end/label`` (``snr``) and
      the word that follows it, its unit (``dB``);
    * for a scalar dimension, the labeler id and the labeler field of its
      ``source`` (``nisqa``, ``mos``) -- unless that word is itself the name of a
      declared dimension (``noise``, ``loudness``: naming a dimension is allowed).
``score_ref`` -- ``4/5``, ``3 out of five`` for every integer scale maximum that
    a scalar dimension declares, and ``score of 3`` / ``rating of 4``.
``percent`` -- ``20 %`` or the word ``percent``.
``number`` -- any number that is left once the time expressions are removed
    (:func:`~autosqa.core.text.spans.strip_time_expressions`); switch off with
    ``numbers=False``.

``ignore_tokens`` removes generated tokens that are ordinary words in the
user's descriptions. :meth:`LeakDetector.describe` lists what is in force, and
the description steps print it, so nobody has to guess what was generated.
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from autosqa.core.errors import ConfigError
from autosqa.core.text.spans import strip_time_expressions

__all__ = ["LeakDetector", "LeakHit", "build_leak_detector", "generated_patterns", "metric_tokens"]

#: Event fields every event line may print without them being a measurement.
STANDARD_EVENT_FIELDS = frozenset({"type", "start", "end", "label"})
#: ``source`` producers that are not labelers (their name is not a metric name).
NON_LABELER_PRODUCERS = frozenset({"manifest", "inject"})

_ACRONYM = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]*[A-Z][A-Z0-9]*(?![A-Za-z0-9])")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_PERCENT = r"\d+\s*%|\bpercent\b"
_SCORE_WORDS = r"\bscore of \d|\brating of \d"
_NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
_FORMATTER = string.Formatter()


@dataclass(frozen=True)
class LeakHit:
    """One leak: ``reason`` (``metric:STOI``, ``score_ref``, ``percent``, ``number``) and the matched text."""

    reason: str
    match: str


class LeakDetector:
    """A compiled set of leak patterns; build one with :func:`build_leak_detector`."""

    def __init__(self, patterns: Sequence[tuple[str, str]], *, numbers: bool = True):
        self.numbers = bool(numbers)
        self._sources = [(reason, source) for reason, source in patterns]
        self._compiled = [(reason, re.compile(source, re.IGNORECASE)) for reason, source in patterns]

    def all(self, text: str | None) -> list[LeakHit]:
        """Every leak in ``text``: one hit per pattern that matches, then the first stray number."""
        text = text or ""
        hits = []
        for reason, pattern in self._compiled:
            m = pattern.search(text)
            if m:
                hits.append(LeakHit(reason, m.group(0)))
        if self.numbers:
            m = _NUMBER.search(strip_time_expressions(text))
            if m:
                hits.append(LeakHit("number", m.group(0)))
        return hits

    def first(self, text: str | None) -> LeakHit | None:
        """The first leak in pattern order, or ``None`` for a clean text."""
        hits = self.all(text)
        return hits[0] if hits else None

    def describe(self) -> list[str]:
        """``reason: regex`` lines for summaries and reports."""
        lines = [f"{reason}: {source}" for reason, source in self._sources]
        if self.numbers:
            lines.append("number: any number outside a time expression")
        return lines


def _token_pattern(token: str) -> str:
    """Whole-word pattern of one token; ``_`` also matches ``-``, a space or nothing (``nisqa_tts``: "NISQA-TTS")."""
    body = r"[-_\s]?".join(re.escape(part) for part in token.split("_"))
    return rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])"


def _is_scalar(spec: Any) -> bool:
    """A scalar dimension: the built-in kind, or any kind that declares a numeric ``params.range``."""
    rng = (getattr(spec, "params", None) or {}).get("range")
    return getattr(spec, "kind", None) == "scalar" or (isinstance(rng, (list, tuple)) and len(rng) == 2)


def _event_lines(spec: Any) -> list[str]:
    """The ``[Data]`` line of an event dimension (``params.describe.line``); the target line is not shown to the describer."""
    block = (getattr(spec, "params", None) or {}).get("describe")
    if isinstance(block, Mapping) and isinstance(block.get("line"), str):
        return [block["line"]]
    return []


def _line_tokens(line: str) -> list[str]:
    """Tokens of one event line: its non-standard placeholders, the unit after each, the acronyms of its text."""
    tokens: list[str] = []
    try:
        parsed = list(_FORMATTER.parse(line))
    except ValueError:
        return tokens  # the dimension loader reports malformed templates; nothing to generate from
    previous_field: str | None = None
    for literal, field_name, _spec, _conv in parsed:
        if previous_field is not None and previous_field not in STANDARD_EVENT_FIELDS:
            unit = re.match(r"\s*([A-Za-z%]+)", literal or "")
            if unit:
                tokens.append(unit.group(1))
        tokens.extend(_ACRONYM.findall(literal or ""))
        if field_name:
            base = re.split(r"[.\[]", field_name, maxsplit=1)[0]
            if base and base not in STANDARD_EVENT_FIELDS:
                tokens.append(base)
            previous_field = base
        else:
            previous_field = None
    return tokens


def metric_tokens(dims: Iterable[Any]) -> list[str]:
    """The metric-name tokens the declarations give rise to, in first-seen order, deduplicated case-insensitively."""
    dims = list(dims)
    names = {str(getattr(spec, "name", "")).lower() for spec in dims}
    found: list[str] = []
    for spec in dims:
        params = getattr(spec, "params", None) or {}
        for text in (getattr(spec, "display", None), params.get("scale")):
            if isinstance(text, str):
                found.extend(_ACRONYM.findall(text))
        for line in _event_lines(spec):
            found.extend(_line_tokens(line))
        source = getattr(spec, "source", None)
        if _is_scalar(spec) and isinstance(source, str) and "." in source:
            producer, field = source.split(".", 1)
            if producer not in NON_LABELER_PRODUCERS:
                found.extend(t for t in (producer, field) if t.lower() not in names)
    tokens: list[str] = []
    seen: set[str] = set()
    for token in found:
        key = token.lower()
        if key and key not in seen:
            seen.add(key)
            tokens.append(token)
    return tokens


def _scale_maxima(dims: Iterable[Any]) -> list[int]:
    maxima: list[int] = []
    for spec in dims:
        rng = (getattr(spec, "params", None) or {}).get("range")
        if not _is_scalar(spec) or not isinstance(rng, (list, tuple)) or len(rng) != 2:
            continue
        hi = rng[1]
        if isinstance(hi, bool) or not isinstance(hi, (int, float)) or hi != int(hi) or hi < 2:
            continue
        if int(hi) not in maxima:
            maxima.append(int(hi))
    return maxima


def generated_patterns(dims: Iterable[Any], *, ignore_tokens: Iterable[str] = ()) -> list[tuple[str, str]]:
    """``(reason, regex source)`` pairs generated from the dimension declarations (see the module docstring)."""
    dims = list(dims)
    ignored = {str(t).lower() for t in ignore_tokens}
    patterns = [(f"metric:{t}", _token_pattern(t)) for t in metric_tokens(dims) if t.lower() not in ignored]
    score = [_SCORE_WORDS]
    for hi in _scale_maxima(dims):
        word = _NUMBER_WORDS.get(hi)
        out_of = f"{hi}|{word}" if word else str(hi)
        score.append(rf"\d\s*/\s*{hi}\b")
        score.append(rf"\b\d+(?:\.\d+)?\s+out of\s+(?:{out_of})\b")
    patterns.append(("score_ref", "|".join(score)))
    patterns.append(("percent", _PERCENT))
    return patterns


def build_leak_detector(
    dims: Iterable[Any],
    *,
    ignore_tokens: Sequence[str] = (),
    numbers: bool = True,
    where: str = "describe.leak",
) -> LeakDetector:
    """The detector for ``dims``: the generated patterns and nothing else; ``where`` prefixes config errors."""
    if isinstance(ignore_tokens, str) or not isinstance(ignore_tokens, Sequence) or not all(isinstance(x, str) and x for x in ignore_tokens):
        raise ConfigError(f"expected a list of non-empty strings, got {ignore_tokens!r}", path=f"{where}.ignore_tokens")
    if not isinstance(numbers, bool):
        raise ConfigError(f"expected true or false, got {numbers!r}", path=f"{where}.numbers")
    return LeakDetector(generated_patterns(dims, ignore_tokens=ignore_tokens), numbers=numbers)
