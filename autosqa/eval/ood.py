"""Scoring against external ratings: predictions on another dataset vs that dataset's own (human) scores.

The ratings of a dataset come as a CSV *reference table*: an ``id`` column (the
clip id) and one column per scalar dimension it rates, named by the dimension's
``name``; an empty cell means the dataset has no rating of that dimension for
that clip::

    id,overall,noise
    c01.wav,3.2,4.0
    c02.wav,1.8,

Predictions are the usual ``{"id": "<clip id>_<task_id>", "response": ...}``
rows (the questions are the dimensions' own, see ``autosqa eval convert``). A
prediction is read like an in-domain scalar answer (first number in
``eval.parse_range``) and paired with the rating of its clip and dimension, in
file order. A prediction for a clip the table does not list stops the
evaluation; a prediction of a dimension the dataset does not rate is counted in
``no_reference`` and left out.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.datagen.describe.config import format_ids
from autosqa.dimensions import DimensionSpec
from autosqa.eval.answers import eval_kind, first_number, parse_range
from autosqa.eval.rows import TaskIndex, response_text
from autosqa.eval.scoring import fmt, score_scalar

__all__ = ["evaluate_ratings", "ood_table_md", "read_reference_table"]


def read_reference_table(path: str | Path, dims: Sequence[DimensionSpec]) -> dict[str, dict[str, float | None]]:
    """``clip id -> {dimension name: rating or None}`` from a reference table."""
    scalar = {s.name for s in dims if eval_kind(s) == "scalar"}
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        if "id" not in cols:
            raise ContractError(f"{path}: the reference table needs an 'id' column, has {cols}")
        unknown = [c for c in cols if c != "id" and c not in scalar]
        if unknown:
            raise ContractError(f"{path}: columns {unknown} are not scalar dimensions of the dimensions file ({sorted(scalar)})")
        out: dict[str, dict[str, float | None]] = {}
        bad = []
        for n, row in enumerate(reader, 2):
            cid = (row.get("id") or "").strip()
            if not cid or cid in out:
                raise ContractError(f"{path}:{n}: empty or repeated id {cid!r}")
            values: dict[str, float | None] = {}
            for c in cols:
                if c == "id":
                    continue
                cell = (row.get(c) or "").strip()
                if not cell:
                    values[c] = None
                    continue
                try:
                    v = float(cell)
                except ValueError:
                    v = math.nan
                if not math.isfinite(v):
                    bad.append(f"{n}:{c}={cell!r}")
                values[c] = v
            out[cid] = values
    if bad:
        raise ContractError(f"{path}: ratings that are not numbers: {format_ids(bad)}")
    return out


def evaluate_ratings(dims: Sequence[DimensionSpec], preds: Sequence[Mapping[str, Any]],
                     reference: Mapping[str, Mapping[str, float | None]]) -> dict[str, Any]:
    """``{dimension name: scalar block + no_reference}`` for the dimensions the predictions ask about."""
    index = TaskIndex(dims)
    ids = [p.get("id") for p in preds]
    if not all(isinstance(i, str) for i in ids):
        raise ContractError("every prediction needs a string 'id' (<clip id>_<task_id>)")
    duplicate = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicate:
        raise ContractError(f"{len(duplicate)} prediction id(s) occur more than once: {format_ids(duplicate)}")
    pairs: dict[str, list[tuple[float, float | None]]] = defaultdict(list)
    no_ref: dict[str, int] = defaultdict(int)
    unknown_clip, not_scalar = [], []
    order: list[str] = []
    for p, (cid, spec) in zip(preds, index.split_all(ids), strict=True):
        if eval_kind(spec) != "scalar":
            not_scalar.append(p["id"])
            continue
        if cid not in reference:
            unknown_clip.append(p["id"])
            continue
        if spec.name not in order:
            order.append(spec.name)
        g = reference[cid].get(spec.name)
        if g is None:
            no_ref[spec.name] += 1
            continue
        response = response_text(p, what=f"prediction id {p['id']!r}")
        pairs[spec.name].append((g, first_number(response, *parse_range(spec))))
    if unknown_clip or not_scalar:
        raise ContractError(
            f"{len(unknown_clip)} prediction(s) for clips the reference table does not list ({format_ids(unknown_clip)}); "
            f"{len(not_scalar)} prediction(s) of non-scalar dimensions ({format_ids(not_scalar)})"
        )
    names = [s.name for s in dims if s.name in order]
    return {name: {**score_scalar(pairs[name]), "no_reference": no_ref[name]} for name in names}


def ood_table_md(results: Mapping[str, Mapping[str, Mapping[str, Any]]], dims: Sequence[DimensionSpec]) -> str:
    """One row per dataset; PCC / SRCC / MAE per rated dimension (``—`` where a dataset has no rating)."""
    names = [s for s in dims if any(s.name in r and r[s.name]["n"] for r in results.values())]
    head = "| dataset | " + " | ".join(f"{s.label} PCC | {s.label} SRCC | {s.label} MAE | {s.label} n" for s in names) + " |"
    lines = ["## Ratings of other datasets", "", head, "|---" + "|--:" * (4 * len(names)) + "|"]
    for ds, res in results.items():
        cells = []
        for s in names:
            m = res.get(s.name)
            cells += [fmt(m["PCC"]), fmt(m["SRCC"]), fmt(m["MAE"]), str(m["n"])] if m and m["n"] else ["—"] * 4
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
