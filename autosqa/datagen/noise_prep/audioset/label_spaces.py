"""The AudioSet label space (registry ``LABEL_SPACES``).

``audioset_leaves`` -- ``{use: audioset_leaves, table: leaves.csv}``
    The vocabulary is the AudioSet nodes listed in ``table`` (columns
    ``label_id, label, category``; ``label`` = the full AudioSet display name,
    e.g. ``"Gunshot, gunfire"``). Only the table is read, so scoring needs no
    ontology file. ``canon`` folds, case-insensitively, the full name or any
    comma-separated piece of it ("gunfire") to the full name and never merges
    two nodes (an alias claimed by two nodes is a configuration error; so is a
    label or a label_id listed twice). ``relation`` is exact only: a coarser
    match would quietly reintroduce hierarchy credit. ``category`` is the
    table's column (the ontology top level).
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, ContractError
from autosqa.datagen.noise_prep.audioset.ontology import Ontology
from autosqa.datagen.noise_prep.config import (
    PLAN_SECTION,
    check_unknown_keys,
    format_ids,
    require_key,
    resolve_path,
)
from autosqa.datagen.noise_prep.registry import LABEL_SPACES

__all__ = ["AudioSetLeaves", "audioset_leaves", "leaves_table_from_catalog", "load_ontology"]

_ONTOLOGY_CACHE: dict[Path, Ontology] = {}


def load_ontology(path: str | Path) -> Ontology:
    """Load (and memoise per path) an ontology file."""
    path = Path(path).resolve()
    if path not in _ONTOLOGY_CACHE:
        _ONTOLOGY_CACHE[path] = Ontology(path)
    return _ONTOLOGY_CACHE[path]


def _read_table(path: Path, required: Sequence[str], where: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise ConfigError(f"label table not found: {path}", path=f"{where}.table")
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise ConfigError(f"label table {path} lacks column(s) {missing}", path=f"{where}.table")
        return list(reader)


def _table_path(cfg: Mapping[str, Any], base_dir: Path, where: str) -> Path:
    return resolve_path(require_key(cfg, "table", where=where, type_=str), base_dir, path=f"{where}.table")


def _pieces(name: str) -> list[str]:
    """The full display name and each comma-separated piece, lower-cased and stripped."""
    keys = [name.strip().lower()] + [p.strip().lower() for p in name.split(",")]
    return [k for k in dict.fromkeys(keys) if k]


class AudioSetLeaves:
    """The AudioSet nodes of a table, with alias folding and exact relation only."""

    def __init__(self, rows: Sequence[Mapping[str, str]], *, where: str = f"{PLAN_SECTION}.label_space"):
        self._labels: list[str] = []
        self._id: dict[str, str] = {}
        self._category: dict[str, str | None] = {}
        self._canon: dict[str, str] = {}
        problems: list[str] = []
        seen_ids: dict[str, str] = {}
        for i, r in enumerate(rows, 2):
            label_id, label = (r.get("label_id") or "").strip(), (r.get("label") or "").strip()
            if not label_id or not label:
                problems.append(f"row {i}: empty label_id or label")
                continue
            if label in self._id:
                problems.append(f"row {i}: label {label!r} listed twice")
                continue
            if label_id in seen_ids:
                problems.append(f"row {i}: label_id {label_id!r} already used by {seen_ids[label_id]!r}")
                continue
            seen_ids[label_id] = label
            self._labels.append(label)
            self._id[label] = label_id
            self._category[label] = (r.get("category") or "").strip() or None
            for key in _pieces(label):
                owner = self._canon.get(key)
                if owner is not None and owner != label:
                    problems.append(f"alias {key!r} is claimed by both {owner!r} and {label!r}")
                self._canon[key] = label
        if problems:
            raise ConfigError(f"invalid audioset_leaves table: {format_ids(problems)}", path=f"{where}.table")
        if not self._labels:
            raise ConfigError("audioset_leaves table is empty", path=f"{where}.table")

    def canon(self, label: str) -> str | None:
        return self._canon.get((label or "").strip().lower())

    def labels(self) -> Sequence[str]:
        return tuple(self._labels)

    def category(self, label: str) -> str | None:
        c = self.canon(label)
        return None if c is None else self._category[c]

    def label_id(self, label: str) -> str | None:
        c = self.canon(label)
        return None if c is None else self._id[c]

    def relation(self, a: str, b: str) -> str:
        ca, cb = self.canon(a), self.canon(b)
        if ca is None or cb is None:
            return "unknown"
        return "exact" if ca == cb else "unrelated"

    def __len__(self) -> int:
        return len(self._labels)

    def __contains__(self, label: object) -> bool:
        return isinstance(label, str) and self.canon(label) is not None


@LABEL_SPACES.register("audioset_leaves")
def audioset_leaves(cfg: Mapping[str, Any], *, base_dir: Path, catalog_labels: Sequence[str] | None = None) -> AudioSetLeaves:
    where = f"{PLAN_SECTION}.label_space"
    check_unknown_keys(cfg, ("table",), where=where)
    table = _table_path(cfg, base_dir, where)
    return AudioSetLeaves(_read_table(table, ("label_id", "label"), where), where=where)


audioset_leaves.file_keys = ("table",)  # type: ignore[attr-defined]


def leaves_table_from_catalog(records: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Rows ``label_id, label, category`` of every distinct node in AudioSet catalog records.

    This is how ``configs/label_space/audioset_leaves.csv`` is made from a catalog
    (``steps/noise.catalog/records.jsonl``). Every record must carry a
    ``label_id``, and one node must always carry the same label and category.
    """
    seen: dict[str, dict[str, str]] = {}
    problems: list[str] = []
    for rec in records:
        lid = rec.get("label_id")
        if not lid:
            problems.append(f"{rec.get('clip_id')}: no label_id")
            continue
        row = {"label_id": lid, "label": rec["label"], "category": rec.get("category") or ""}
        first = seen.setdefault(lid, row)
        if first != row:
            problems.append(f"{rec.get('clip_id')}: node {lid} is {row} here but {first} elsewhere")
    if problems:
        raise ContractError(f"cannot derive a leaves table: {format_ids(problems)}")
    return sorted(seen.values(), key=lambda r: (r["category"], r["label"]))
