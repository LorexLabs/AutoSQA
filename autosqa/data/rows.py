"""Chat rows: one training example in the JSON Lines layout ms-swift reads.

A row is one question about one clip and its answer::

    {"messages": [{"role": "user", "content": [{"type": "audio", "audio": "<audio path>"},
                                               {"type": "text", "text": "<question>"}]},
                  {"role": "assistant", "content": [{"type": "text", "text": "<target>"}]}],
     "id": "<clip id>_<task_id>"}

The question is the dimension's ``question`` (or the text of its
``question_file``), the target is the dimension kind's ``format_target`` of the
clip's value, and ``task_id`` is the dimension's ``task_id``. Rows are written
with ``json.dumps(row, ensure_ascii=False)``, keys in the order above, so that
the same records always give byte-identical files (the released AutoSQA-1k
training files were written the same way).

Inside the run directory the audio path is the record's ``audio_path``,
relative to the run directory; ``autosqa data export`` rewrites it to an
absolute path (:func:`with_audio`), because ms-swift does not resolve relative
audio paths.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.dimensions import DimensionSpec, MissingValue, kind_of

__all__ = [
    "SPLITS",
    "chat_row",
    "clip_targets",
    "dump_row",
    "row_audio",
    "row_id",
    "with_audio",
]

#: The speech splits, in the order their files are written.
SPLITS = ("train", "val", "test")


def row_id(clip_id: str, task_id: str) -> str:
    """``<clip id>_<task_id>``: the id of a training row."""
    return f"{clip_id}_{task_id}"


def chat_row(row_id_: str, audio: str, question: str, target: str) -> dict[str, Any]:
    """One chat row (see the module docstring for the layout)."""
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio},
                    {"type": "text", "text": question},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": target}],
            },
        ],
        "id": row_id_,
    }


def dump_row(row: Mapping[str, Any]) -> str:
    """One JSON Lines line of a row, without the newline."""
    return json.dumps(row, ensure_ascii=False)


def row_audio(row: Mapping[str, Any]) -> str:
    """The audio path of a row (the ``audio`` item of the user turn)."""
    for item in row["messages"][0]["content"]:
        if item.get("type") == "audio":
            return item["audio"]
    raise ContractError(f"row {row.get('id')!r} has no audio item in its user turn")


def with_audio(row: dict[str, Any], audio: str) -> dict[str, Any]:
    """``row`` with the audio path of its user turn replaced (in place; returned for chaining)."""
    for item in row["messages"][0]["content"]:
        if item.get("type") == "audio":
            item["audio"] = audio
            return row
    raise ContractError(f"row {row.get('id')!r} has no audio item in its user turn")


def clip_targets(record: Mapping[str, Any], dims: Sequence[DimensionSpec]) -> tuple[dict[str, str], dict[str, str]]:
    """``(targets, problems)`` of one clip: ``task_id -> target`` for ``dims``, in declaration order.

    ``problems`` maps the name of every dimension whose target could not be
    built to the reason (a missing value, a value the kind refuses, an empty
    target); the caller collects them over all clips and stops with the ids.
    """
    targets: dict[str, str] = {}
    problems: dict[str, str] = {}
    for spec in dims:
        kind = kind_of(spec)
        try:
            text = kind.format_target(kind.value_of(record, spec), spec, record=record)
        except MissingValue:
            problems[spec.name] = "missing value"
            continue
        except ContractError as exc:
            problems[spec.name] = str(exc)
            continue
        if not isinstance(text, str) or not text.strip():
            problems[spec.name] = f"empty target {text!r}"
            continue
        targets[spec.task_id] = text
    return targets, problems
