"""Rows and predictions: what the evaluation reads, and how ``swift infer`` output becomes a prediction file.

*Rows* are the chat rows of :mod:`autosqa.data.rows` (``autosqa data stage1`` /
``stage2`` write them): ``{"messages": [user, assistant], "id": "<clip id>_<task_id>"}``.
The assistant turn is the reference answer.

A *prediction file* is JSON Lines with one object per answered row::

    {"id": "<clip id>_<task_id>", "response": "<the model's answer>"}

``response`` must be a string; other keys are ignored. ``swift infer`` writes its results in input order
without the row id; :func:`from_swift` joins them back to the rows by position
and requires evidence that checks the join: the same reference answer for a
labelled row, or the same audio file for a target-free row.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.core.io import atomic_open
from autosqa.datagen.describe.config import format_ids
from autosqa.dimensions import DimensionSpec
from autosqa.eval.answers import answer_text

__all__ = [
    "TaskIndex",
    "from_swift",
    "predictions_by_id",
    "read_jsonl",
    "reference_text",
    "response_text",
    "write_jsonl",
]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Every non-empty line of a JSON Lines file; a broken line stops with its number."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"{path}:{n}: not a JSON line: {exc}") from None
            if not isinstance(value, dict):
                raise ContractError(f"{path}:{n}: a JSON line must be an object, got {type(value).__name__}")
            out.append(value)
    return out


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    n = 0
    with atomic_open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def response_text(record: Mapping[str, Any], *, what: str) -> str:
    """A model/extractor response, which must be present and be a string (an empty string is valid)."""
    if "response" not in record or not isinstance(record["response"], str):
        raise ContractError(f"{what}: 'response' must be a string: {str(dict(record))[:300]}")
    return record["response"]


def reference_text(row: Mapping[str, Any]) -> str:
    """The assistant turn of a chat row: the reference answer."""
    messages = row.get("messages") or []
    if not messages or messages[-1].get("role", "assistant") != "assistant":
        raise ContractError(f"row {row.get('id')!r} does not end with an assistant turn")
    return answer_text(messages[-1].get("content"))


def _row_audio(row: Mapping[str, Any]) -> str | None:
    for message in row.get("messages") or []:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping) and part.get("type") == "audio":
                    return part.get("audio")
    return None


class TaskIndex:
    """Maps a row id ``<clip id>_<task_id>`` to the clip id and the dimension with that ``task_id``."""

    def __init__(self, dims: Sequence[DimensionSpec]):
        self.by_task = {spec.task_id: spec for spec in dims}
        # Longest task id first: "Noise_description" must win over a task id "description".
        self._suffixes = sorted(self.by_task, key=len, reverse=True)

    def split(self, row_id: str) -> tuple[str, DimensionSpec] | None:
        for task in self._suffixes:
            if row_id.endswith("_" + task) and len(row_id) > len(task) + 1:
                return row_id[: -len(task) - 1], self.by_task[task]
        return None

    def split_all(self, row_ids: Iterable[str]) -> list[tuple[str, DimensionSpec]]:
        """``split`` every id; ids of no declared task stop the evaluation, listed."""
        out, unknown = [], []
        for row_id in row_ids:
            hit = self.split(row_id)
            if hit is None:
                unknown.append(row_id)
            else:
                out.append(hit)
        if unknown:
            raise ContractError(
                f"{len(unknown)} row id(s) end in no task_id of the dimensions file "
                f"(known: {sorted(self.by_task)}): {format_ids(unknown)}"
            )
        return out


def predictions_by_id(preds: Sequence[Mapping[str, Any]], row_ids: Sequence[str], *, what: str) -> list[str]:
    """The prediction text of every row id, in that order. Missing, duplicate or extra ids stop the evaluation."""
    by_id: dict[str, str] = {}
    dup = []
    for p in preds:
        rid = p.get("id")
        if not isinstance(rid, str):
            raise ContractError(f"{what}: a prediction has no string 'id': {dict(p)!r}"[:300])
        if rid in by_id:
            dup.append(rid)
        by_id[rid] = response_text(p, what=f"{what}, id {rid!r}")
    if dup:
        raise ContractError(f"{what}: {len(dup)} id(s) occur more than once: {format_ids(dup)}")
    wanted = set(row_ids)
    missing = [r for r in row_ids if r not in by_id]
    extra = [r for r in by_id if r not in wanted]
    if missing or extra:
        raise ContractError(
            f"{what}: predictions and rows do not match: {len(missing)} row(s) without a prediction "
            f"({format_ids(missing)}), {len(extra)} prediction(s) for no row ({format_ids(extra)})"
        )
    return [by_id[r] for r in row_ids]


def _swift_label(result: Mapping[str, Any]) -> str | None:
    labels = result.get("labels")
    if labels is None:
        return None
    if isinstance(labels, str):
        return labels
    return answer_text(labels)


def from_swift(rows: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Prediction rows ``{"id", "response"}`` from the results ``swift infer`` wrote for ``rows``, joined by position.

    The join is checked row by row: the result's ``labels`` must equal a non-empty
    reference answer. A target-free row must carry the same audio in the result.
    Any missing evidence or mismatch stops the conversion, because a shifted
    file would otherwise score every answer against the wrong reference.
    """
    if len(rows) != len(results):
        raise ContractError(f"{len(results)} swift result(s) for {len(rows)} row(s)")
    bad_label, missing_label, bad_audio, missing_audio, out = [], [], [], [], []
    for row, res in zip(rows, results, strict=True):
        rid = row.get("id")
        if not isinstance(rid, str):
            raise ContractError(f"a row has no string 'id': {str(row)[:300]}")
        want = reference_text(row)
        got = _swift_label(res)
        if want:
            if got is None:
                missing_label.append(rid)
            elif got != want:
                bad_label.append(rid)
        a, b = _row_audio(row), _row_audio(res)
        if a is not None:
            if b is None:
                if not want:  # target-free rows need audio as their alignment evidence
                    missing_audio.append(rid)
            elif a != b:
                bad_audio.append(rid)
        elif not want:
            missing_audio.append(rid)
        out.append({"id": rid, "response": response_text(res, what=f"swift result for id {rid!r}")})
    if bad_label or missing_label or bad_audio or missing_audio:
        raise ContractError(
            "the swift results are not aligned with the rows: "
            f"{len(bad_label)} carry another reference answer ({format_ids(bad_label)}), "
            f"{len(missing_label)} do not carry the row's reference answer ({format_ids(missing_label)}), "
            f"{len(bad_audio)} another audio file ({format_ids(bad_audio)}), "
            f"{len(missing_audio)} target-free row(s) have no checkable audio ({format_ids(missing_audio)})"
        )
    return out
