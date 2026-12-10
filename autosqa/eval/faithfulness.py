"""Faithfulness of descriptions: the labels a text LLM recovers from a description, scored like direct answers.

An *extraction file* holds one line per described clip: ``{"id": "<clip id>",
"response": "<the extractor's reply>"}``. The reply must contain one JSON object
(the first ``{`` to the last ``}`` is read) whose keys are dimension names and
whose values follow each kind's ``extract_schema``: a number for a scalar, a
label for a categorical dimension, a list of ``{start, end, label}`` for an
event dimension. A reply without such an object counts as an extraction that
stated nothing (``json_failed``).

The recovered values are scored with the metric blocks of the direct answers
(:mod:`autosqa.eval.scoring`), against one of two references:

``gold``  the reference answers of the stage-1 rows: how much of the labels survives into
          the description (*faithfulness*);
``pred``  the model's own stage-1 answers on the same clips: whether the description agrees
          with what the model says when asked directly (*self-consistency*).

Reading rules for extracted values: a scalar is used when it is a number inside
``eval.parse_range`` (a string is read like an answer); a categorical value is
the label it names (or whose target text it is), ignoring case; an event counts
only with a usable time span (two numbers, end after start) -- a dimension
judgement in prose ("slightly muffled timbre") is not an event, a written event
carries its time. The extraction file must cover exactly the reference clips;
missing, repeated or extra ids stop the evaluation.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.datagen.describe.config import format_ids
from autosqa.dimensions import DimensionSpec
from autosqa.eval.answers import Event, EventAnswer, eval_kind, event_parser, first_number, parse_range
from autosqa.eval.indomain import predicted_value, reference_value, score_dimension
from autosqa.eval.rows import TaskIndex, predictions_by_id, reference_text, response_text
from autosqa.eval.scoring import check_eval_settings

__all__ = ["evaluate_faithfulness", "extracted_value", "parse_extraction"]

_OBJECT = re.compile(r"\{.*\}", re.S)


def parse_extraction(text: str | None) -> dict[str, Any] | None:
    """The JSON object in an extractor reply, or ``None``."""
    m = _OBJECT.search(text or "")
    if not m:
        return None
    try:
        value = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        value = float(v)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def extracted_value(value: Any, spec: DimensionSpec) -> Any:
    """An extracted field read as the value a direct answer of ``spec`` would give."""
    kind = eval_kind(spec)
    if kind == "scalar":
        if isinstance(value, str):
            return first_number(value, *parse_range(spec))
        v = _number(value)
        lo, hi = parse_range(spec)
        return v if v is not None and lo <= v <= hi else None
    if kind == "categorical":
        if not isinstance(value, str):
            return None
        said = value.strip().casefold()
        for label, target in spec.params["target"].items():
            if said in (label.strip().casefold(), target.strip().casefold()):
                return label
        return None
    if kind == "event":
        if value is None:
            return EventAnswer(())
        if not isinstance(value, list):
            return EventAnswer((), unparsed=True)
        events = []
        for ev in value:
            if not isinstance(ev, Mapping):
                continue
            a, b = _number(ev.get("start")), _number(ev.get("end"))
            if a is None or b is None or b <= a:
                continue
            label = ev.get("label")
            events.append(Event(a, b, label.strip() if isinstance(label, str) else ""))
        return EventAnswer(tuple(events))
    return value.strip() if isinstance(value, str) else ""


def evaluate_faithfulness(dims: Sequence[DimensionSpec], rows: Sequence[Mapping[str, Any]],
                          extractions: Sequence[Mapping[str, Any]], *,
                          preds: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Score ``extractions`` against the rows' references (``preds`` None) or against ``preds`` (self-consistency)."""
    ids = [row.get("id") for row in rows]
    if not all(isinstance(i, str) for i in ids):
        raise ContractError("every row needs a string 'id' (<clip id>_<task_id>)")
    duplicate_rows = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicate_rows:
        raise ContractError(f"{len(duplicate_rows)} row id(s) occur more than once: {format_ids(duplicate_rows)}")
    split = TaskIndex(dims).split_all(ids)
    answers = predictions_by_id(preds, ids, what="predictions") if preds is not None else None

    parsers = {}
    for spec in dims:
        check_eval_settings(spec)
        if eval_kind(spec) == "event":
            parsers[spec.name] = event_parser(spec)

    # reference value per clip and dimension
    ref: dict[str, dict[str, Any]] = defaultdict(dict)
    unreadable = []
    for i, (row, (cid, spec)) in enumerate(zip(rows, split, strict=True)):
        if eval_kind(spec) == "text":
            continue
        parser = parsers.get(spec.name)
        if answers is None:
            try:
                ref[cid][spec.name] = reference_value(reference_text(row), spec, parser)
            except ValueError:
                unreadable.append(ids[i])
        else:
            ref[cid][spec.name] = predicted_value(answers[i], spec, parser)
    if unreadable:
        raise ContractError(f"{len(unreadable)} reference answer(s) cannot be read: {format_ids(unreadable)}")

    extracted: dict[str, dict[str, Any] | None] = {}
    dup, unknown = [], []
    for line in extractions:
        cid = line.get("id")
        if not isinstance(cid, str):
            raise ContractError(f"an extraction has no string 'id' (clip id): {str(line)[:300]}")
        if cid in extracted:
            dup.append(cid)
        if cid not in ref:
            unknown.append(cid)
        extracted[cid] = parse_extraction(response_text(line, what=f"extraction id {cid!r}"))
    missing = [cid for cid in ref if cid not in extracted]
    if dup or unknown or missing:
        raise ContractError(
            f"extractions: {len(dup)} repeated clip id(s) ({format_ids(dup)}), "
            f"{len(unknown)} clip(s) the reference rows do not have ({format_ids(unknown)}), "
            f"{len(missing)} reference clip(s) without an extraction ({format_ids(missing)})"
        )

    clips = list(extracted)  # extraction order: the order the sums run in
    out: dict[str, Any] = {}
    for spec in dims:
        if eval_kind(spec) == "text":
            continue
        refs, got = [], []
        for c in clips:
            if spec.name not in ref[c]:
                continue
            r = ref[c][spec.name]
            if eval_kind(spec) == "scalar" and r is None:  # a self-consistency reference without a number
                continue
            refs.append(r)
            fields = extracted[c]
            got.append(extracted_value(fields.get(spec.name) if fields else None, spec))
        if refs:
            out[spec.name] = score_dimension(spec, refs, got)
    return {
        "reference": "gold" if preds is None else "pred",
        "clips": len(clips),
        "json_failed": sum(extracted[c] is None for c in clips),
        "dimensions": out,
    }
