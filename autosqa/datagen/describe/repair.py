"""Run-on detection and truncation repair of a generated description.

What goes wrong. A describer prompted with worked examples sometimes does not
stop at the end of its turn: it writes a correct description and then replays
the prompt ("\\nuser\\n--- Example 1 ---\\nInput: [Data] Background noise: 4.39,
..."). The drift starts *before* the visible marker: the sentence in front of it
is often copied from an example (another example's event span). Delivering the
examples as chat turns was measured and is worse, and with greedy decoding a
re-run reproduces the same text, so the remedy is a post-generation cut.

The repair (:func:`repair`). Walk the sentences and cut at the first one that
asserts something the record does not support:

* a **run-on marker** (:func:`runon_pattern`): a chat-role line, the few-shot
  frame (``--- Example``, ``Now label the following sample``), a header of the
  prompt (``[Data]``, ``[Task]``) or a ``[Data]`` label followed by a number
  (``Loudness: 4``). The labels come from the ``[Data]`` template and the
  declared dimensions, not from a fixed list;
* a **stated time span** that matches none of the clip's events
  (:func:`~autosqa.core.text.spans.span_supported`).

What is kept ends at the last complete sentence. The caller verifies the result
(length, no marker left, no unsupported span) and drops what cannot be saved:
a stub is worse than no description.

Every check is derived from the declared dimensions, the prompt texts or the
clip's record -- nothing is matched against a list of previously seen failures;
whether the prose semantically contradicts the record is measured by the
extraction-based faithfulness check of the evaluation stage, not by patterns.
"""

from __future__ import annotations

import re
import string
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from autosqa.core.errors import ConfigError
from autosqa.core.text.spans import DEFAULT_TOLERANCE, span_supported, split_sentences, stated_spans
from autosqa.dimensions.describe import FEWSHOT_JOINER

__all__ = ["RepairResult", "data_labels", "repair", "runon_pattern"]

_FORMATTER = string.Formatter()
_HEADER = re.compile(r"^\[[^\]\n]+\]$")
_ROLE_LINE = r"\n\s*(?:user|assistant|system)\s*\n"
_EXAMPLE_FRAME = r"---\s*(?:End of\s+)?Example"


def data_labels(data_template: str) -> list[str]:
    """The labels of the ``[Data]`` template: the text in front of each ``Label: {placeholder}``."""
    labels: list[str] = []
    try:
        parsed = list(_FORMATTER.parse(data_template))
    except ValueError as exc:
        raise ConfigError(f"data template is malformed: {exc}") from exc
    for literal, field_name, _spec, _conv in parsed:
        if field_name is None:
            continue
        # the label sits on the placeholder's own line, right in front of it: "..., Loudness: {loudness}"
        tail = re.split(r"[\n,;]", literal or "")[-1].strip()
        if tail.endswith(":"):
            label = tail[:-1].strip()
            if label and label not in labels:
                labels.append(label)
    return labels


def _headers(*texts: str) -> list[str]:
    found = []
    for text in texts:
        first = (text or "").strip().split("\n", 1)[0].strip()
        if _HEADER.match(first) and first not in found:
            found.append(first)
    return found


def runon_pattern(dims: Sequence[Any], data_template: str, task_text: str = "") -> re.Pattern[str]:
    """The run-on marker of a prompt built from ``data_template`` / ``task_text`` over ``dims`` (case-insensitive)."""
    labels = list(data_labels(data_template))
    for spec in dims:
        if getattr(spec, "stage", 1) != 1:
            continue
        for label in (getattr(spec, "name", None), getattr(spec, "display", None)):
            if isinstance(label, str) and label and label not in labels:
                labels.append(label)
    parts = [_ROLE_LINE, _EXAMPLE_FRAME, re.escape(FEWSHOT_JOINER.strip())]
    parts.extend(re.escape(h) for h in _headers(data_template, task_text))
    if labels:
        alternatives = "|".join(re.escape(label) for label in sorted(labels, key=len, reverse=True))
        parts.append(rf"(?<![A-Za-z0-9])(?:{alternatives})\s*:\s*\d")
    return re.compile("|".join(parts), re.IGNORECASE)


@dataclass(frozen=True)
class RepairResult:
    """``text``: what is kept; ``triggers``: why a cut was made (empty: the text is untouched)."""

    text: str
    triggers: tuple[str, ...]

    @property
    def hit(self) -> bool:
        return bool(self.triggers)


def repair(
    text: str,
    events: Sequence[tuple[float, float]],
    *,
    runon: re.Pattern[str],
    tol: float = DEFAULT_TOLERANCE,
) -> RepairResult:
    """Cut ``text`` at the first sentence that contradicts the record; see the module docstring.

    ``events`` are the clip's ``(start, end)`` spans. A text without any
    trigger is returned unchanged (not even re-joined).
    """
    if not text:
        return RepairResult(text, ())
    triggers: list[str] = []
    if runon.search(text):
        triggers.append("runon")  # a marker may straddle two sentences ("\nuser\n"); the walk below finds the cut
    kept: list[str] = []
    for sentence in split_sentences(text):
        if runon.search(sentence):
            if "runon" not in triggers:
                triggers.append("runon")
            break
        if any(not span_supported(s, events, tol=tol) for s in stated_spans(sentence)):
            triggers.append("unsupported_span")
            break
        kept.append(sentence)
    if not triggers:
        return RepairResult(text, ())
    head = "".join(kept).strip()
    last = max((head.rfind(c) for c in ".!?"), default=-1)
    if last >= 0:
        head = head[: last + 1]
    return RepairResult(head.strip(), tuple(triggers))
