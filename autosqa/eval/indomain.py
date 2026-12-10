"""In-domain evaluation: a model's answers to the test rows, scored against the rows' reference answers.

Every row is matched to its prediction by id (``<clip id>_<task_id>``) and to its
dimension by ``task_id``; each dimension is read and scored by its kind
(:mod:`autosqa.eval.answers`, :mod:`autosqa.eval.scoring`). A reference answer
that its own reader cannot read (a score that is not a number, a gender text
that is no label's target, an event line outside the frame) stops the
evaluation with the row ids: it means the rows and the dimensions file do not
belong together. Stage-1 and stage-2 rows may be passed together or apart.

A text dimension (the description) is counted, not scored: similarity to the reference description
measures wording and length more than content, so descriptions are evaluated by the labels recovered
from them (:mod:`autosqa.eval.faithfulness`).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.datagen.describe.config import format_ids
from autosqa.dimensions import DimensionSpec
from autosqa.eval.answers import eval_kind, event_parser, first_number, label_of, parse_events, parse_range
from autosqa.eval.rows import TaskIndex, predictions_by_id, reference_text
from autosqa.eval.scoring import check_eval_settings, score_categorical, score_events, score_scalar

__all__ = ["evaluate", "reference_value", "score_dimension"]


def reference_value(text: str, spec: DimensionSpec, parser: Any = None) -> Any:
    """The value of a reference answer; ``ValueError`` when it cannot be read.

    ``None`` is returned for a categorical reference that is the ``absent`` text
    (the row is then left out of the accuracy).
    """
    kind = eval_kind(spec)
    if kind == "scalar":
        value = float(text.strip())
        if not math.isfinite(value):
            raise ValueError(text)
        return value
    if kind == "categorical":
        label = label_of(text, spec)
        if label is None and text.strip().casefold() != str(spec.params.get("absent") or "").strip().casefold():
            raise ValueError(text)
        return label
    if kind == "event":
        answer = parse_events(text, spec, parser)
        if answer.unparsed:
            raise ValueError(text)
        return answer
    return text.strip()


def predicted_value(text: str, spec: DimensionSpec, parser: Any = None) -> Any:
    kind = eval_kind(spec)
    if kind == "scalar":
        return first_number(text, *parse_range(spec))
    if kind == "categorical":
        return label_of(text, spec)
    if kind == "event":
        return parse_events(text, spec, parser)
    return (text or "").strip()


def score_dimension(spec: DimensionSpec, refs: Sequence[Any], preds: Sequence[Any]) -> dict[str, Any]:
    """The metric block of one dimension from aligned reference and predicted values."""
    kind = eval_kind(spec)
    if kind == "scalar":
        return score_scalar(list(zip(refs, preds, strict=True)))
    if kind == "categorical":
        return score_categorical([(r, p) for r, p in zip(refs, preds, strict=True) if r is not None])
    if kind == "event":
        return score_events(list(zip(refs, preds, strict=True)))
    return {"n": len(refs)}  # text: counted, not scored (see the module docstring)


def evaluate(dims: Sequence[DimensionSpec], rows: Sequence[Mapping[str, Any]], preds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``{"rows": n, "dimensions": {name: block}}`` for the dimensions that have rows, in declaration order."""
    ids = [row.get("id") for row in rows]
    if not all(isinstance(i, str) for i in ids):
        raise ContractError("every row needs a string 'id' (<clip id>_<task_id>)")
    dup = sorted(i for i, c in Counter(ids).items() if c > 1)
    if dup:
        raise ContractError(f"{len(dup)} row id(s) occur more than once: {format_ids(dup)}")
    split = TaskIndex(dims).split_all(ids)
    answers = predictions_by_id(preds, ids, what="predictions")

    parsers = {}
    for spec in dims:
        check_eval_settings(spec)
        if eval_kind(spec) == "event":
            parsers[spec.name] = event_parser(spec)

    refs: dict[str, list[Any]] = defaultdict(list)
    got: dict[str, list[Any]] = defaultdict(list)
    unreadable: dict[str, list[str]] = defaultdict(list)
    for row, row_id, (_, spec), answer in zip(rows, ids, split, answers, strict=True):
        parser = parsers.get(spec.name)
        try:
            refs[spec.name].append(reference_value(reference_text(row), spec, parser))
        except ValueError:
            unreadable[spec.name].append(row_id)
            continue
        got[spec.name].append(predicted_value(answer, spec, parser))
    if unreadable:
        raise ContractError(
            "reference answers that their dimension cannot read (do the rows belong to this dimensions file?): "
            + "; ".join(f"{name}: {len(v)} row(s), {format_ids(v)}" for name, v in unreadable.items())
        )
    out = {spec.name: score_dimension(spec, refs[spec.name], got[spec.name])
           for spec in dims if spec.name in refs}
    return {"rows": len(rows), "dimensions": out}
