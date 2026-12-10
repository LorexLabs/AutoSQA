"""Text helpers shared by the description stage and the evaluation stage.

``think``  strips reasoning residue (``<think>...</think>``) from a model response.
``spans``  finds the time spans a text states and checks them against a clip's events.
``leak``   builds, from the dimension declarations, the detector for numbers and metric
           names that a description was told to paraphrase.

Nothing here knows about steps, run directories or models: every function takes
text (and plain records) and returns plain values.
"""

from __future__ import annotations

from autosqa.core.text.leak import LeakDetector, LeakHit, build_leak_detector, generated_patterns
from autosqa.core.text.spans import (
    event_spans,
    span_supported,
    split_sentences,
    stated_spans,
    strip_time_expressions,
    unsupported_spans,
)
from autosqa.core.text.think import has_think_residue, strip_think

__all__ = [
    "LeakDetector",
    "LeakHit",
    "build_leak_detector",
    "event_spans",
    "generated_patterns",
    "has_think_residue",
    "span_supported",
    "split_sentences",
    "stated_spans",
    "strip_think",
    "strip_time_expressions",
    "unsupported_spans",
]
