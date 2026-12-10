"""Clean, repair and validate one generated description; the same checks serve collect, regenerate and audit.

:class:`DescriptionChecker` is built once per run from the dimensions, the
prompt texts, the few-shot examples and the ``describe.collect`` /
``describe.leak`` settings. :meth:`~DescriptionChecker.process` takes the raw
model text and the clip's events and returns an :class:`Outcome`:

``ok``        the text passed every check unchanged (apart from think-stripping and whitespace);
``repaired``  a run-on / contradiction was cut away and what is left passed every check;
``dropped``   no usable text; ``description`` is ``None`` and ``reasons`` says why.

Reasons
-------
``truncated``            the backend reported ``finish_reason: length``: cut at the token limit (checked by collect before any cleaning)
``empty``                nothing left after cleaning
``think_residue``        an unclosed ``<think>`` block: the model never answered
``multi_paragraph``      more than one paragraph (``single_paragraph: true``)
``too_short`` / ``too_long``   outside ``min_words`` / ``max_words``
``truncated_too_short``  a repaired text shorter than ``repair_min_words``
``leak:<what>``          a number or metric name (:mod:`autosqa.core.text.leak`)
``runon``                a run-on marker (:func:`~autosqa.datagen.describe.repair.runon_pattern`)
``example_span``         a stated time span that is an *example's* event, not this clip's
``unsupported_span``     a stated time span that matches no event of the clip

For a ``repaired`` outcome ``reasons`` lists what was cut (``runon``,
``unsupported_span``/``example_span``); for a ``dropped`` one,
what was cut and what still failed afterwards.

Every check is derived from the declared dimensions, the prompt texts or the
clip's record -- nothing is matched against a list of previously seen failures;
whether the prose semantically contradicts the record is measured by the
extraction-based faithfulness check of the evaluation stage, not by patterns.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from autosqa.core.errors import ConfigError
from autosqa.core.text import LeakDetector, event_spans, has_think_residue, strip_think, unsupported_spans
from autosqa.datagen.describe.config import fraction
from autosqa.datagen.describe.repair import repair, runon_pattern

__all__ = ["STATUS_DROPPED", "STATUS_OK", "STATUS_REPAIRED", "DescriptionChecker", "Outcome", "word_count"]

STATUS_OK = "ok"
STATUS_REPAIRED = "repaired"
STATUS_DROPPED = "dropped"

def word_count(text: str | None) -> int:
    return len((text or "").split())


@dataclass(frozen=True)
class Outcome:
    description: str | None
    status: str
    reasons: tuple[str, ...]


class DescriptionChecker:
    """See the module docstring. ``collect_cfg`` is the ``describe.collect`` section with defaults filled in."""

    def __init__(
        self,
        *,
        dims: Sequence[Any],
        data_template: str,
        task_text: str,
        detector: LeakDetector,
        collect_cfg: Mapping[str, Any],
        examples: Sequence[Mapping[str, Any]] = (),
        where: str = "describe.collect",
    ):
        self.detector = detector
        self.runon = runon_pattern(dims, data_template, task_text)
        self.tol = float(collect_cfg["span_tolerance"])
        if isinstance(collect_cfg["span_tolerance"], bool) or not isinstance(collect_cfg["span_tolerance"], (int, float)) or self.tol < 0:
            raise ConfigError(f"expected a non-negative number of seconds, got {collect_cfg['span_tolerance']!r}", path=f"{where}.span_tolerance")
        for key in ("min_words", "repair_min_words"):
            value = collect_cfg[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigError(f"expected a non-negative integer, got {value!r}", path=f"{where}.{key}")
        max_words = collect_cfg["max_words"]
        if max_words is not None and (isinstance(max_words, bool) or not isinstance(max_words, int) or max_words < 1):
            raise ConfigError(f"expected a positive integer or null, got {max_words!r}", path=f"{where}.max_words")
        if not isinstance(collect_cfg["single_paragraph"], bool):
            raise ConfigError(f"expected true or false, got {collect_cfg['single_paragraph']!r}", path=f"{where}.single_paragraph")
        fraction(collect_cfg["max_dropped"], path=f"{where}.max_dropped")
        self.min_words: int = collect_cfg["min_words"]
        self.repair_min_words: int = collect_cfg["repair_min_words"]
        self.max_words: int | None = max_words
        self.single_paragraph: bool = collect_cfg["single_paragraph"]
        self.example_spans: list[tuple[float, float]] = []
        for ex in examples:
            self.example_spans.extend(event_spans(ex["record"].get("events"), where=f"few-shot example '{ex.get('id')}'"))

    # -- detection only (audit, and the verification after a repair) ------------------------

    def span_reasons(self, text: str, spans: Sequence[tuple[float, float]]) -> list[str]:
        """``example_span`` / ``unsupported_span`` for the stated spans that no event of the clip supports."""
        reasons: list[str] = []
        for said in unsupported_spans(text, spans, tol=self.tol):
            copied = any(abs(said[0] - p) < self.tol and abs(said[1] - q) < self.tol for p, q in self.example_spans)
            reason = "example_span" if copied else "unsupported_span"
            if reason not in reasons:
                reasons.append(reason)
        return reasons

    def issues(self, text: str | None, events: Sequence[Mapping[str, Any]] | None, *, repaired: bool = False, where: str = "record") -> list[str]:
        """Every reason ``text`` is not an acceptable description of a clip with ``events`` (empty: acceptable)."""
        text = (text or "").strip()
        if not text:
            return ["empty"]
        spans = event_spans(events, where=where)
        reasons: list[str] = []
        if has_think_residue(text):
            reasons.append("think_residue")
        if self.single_paragraph and len([p for p in text.split("\n") if p.strip()]) > 1:
            reasons.append("multi_paragraph")
        n = word_count(text)
        if repaired and n < self.repair_min_words:
            reasons.append("truncated_too_short")
        elif n < self.min_words:
            reasons.append("too_short")
        if self.max_words is not None and n > self.max_words:
            reasons.append("too_long")
        reasons.extend(f"leak:{hit.reason}" for hit in self.detector.all(text))
        if self.runon.search(text):
            reasons.append("runon")
        reasons.extend(self.span_reasons(text, spans))
        return reasons

    # -- the collect path --------------------------------------------------------------

    def process(self, raw: str | None, events: Sequence[Mapping[str, Any]] | None, *, where: str = "record") -> Outcome:
        """Clean ``raw``, repair a run-on by truncation, validate what is left."""
        text = strip_think(raw)
        if not text:
            return Outcome(None, STATUS_DROPPED, ("empty",))
        if has_think_residue(text):
            return Outcome(None, STATUS_DROPPED, ("think_residue",))
        spans = event_spans(events, where=where)
        result = repair(text, spans, runon=self.runon, tol=self.tol)
        cut = list(result.triggers)
        if "unsupported_span" in cut and self.span_reasons(text, spans) == ["example_span"]:
            cut[cut.index("unsupported_span")] = "example_span"  # every unsupported span is one of the examples' own
        problems = self.issues(result.text, events, repaired=result.hit, where=where)
        if problems:
            merged = list(dict.fromkeys([*cut, *problems]))
            return Outcome(None, STATUS_DROPPED, tuple(merged))
        return Outcome(result.text, STATUS_REPAIRED if result.hit else STATUS_OK, tuple(cut))

    def check_final(self, text: str | None, events: Sequence[Mapping[str, Any]] | None, *, where: str = "record") -> Outcome:
        """Validate a text that is taken as it is (a few-shot example's own description): no repair."""
        problems = self.issues(text, events, where=where)
        if problems:
            return Outcome(None, STATUS_DROPPED, tuple(problems))
        return Outcome((text or "").strip(), STATUS_OK, ())
