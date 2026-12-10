"""Noise sources: the ``csv_dir`` reference implementation and the source loader.

A noise source turns files on disk into :class:`~autosqa.datagen.noise_prep.types.NoiseClip`
metadata. ``csv_dir`` is the one to copy for your own pool: a directory of
audio files plus a CSV that names each clip's file and label::

    noise_prep:
      pool:
        sources:
          - use: csv_dir
            root: noise/mypool         # directory with the audio (relative to the run dir)
            table: clips.csv           # CSV inside root (or an absolute path)
            columns: {path: file}      # optional: rename columns; the CSV must have clip_id, path, label

Required CSV columns (after renaming): ``clip_id``, ``path`` (relative to
``root``), ``label``. Optional: ``category``, ``group_id``, ``label_id``. Any
other column is kept in ``extra``. Empty required cells are an error naming
the rows.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from autosqa.core.config import resolve_path
from autosqa.core.errors import ConfigError, ContractError
from autosqa.core.registry import NOISE_SOURCES
from autosqa.datagen.noise_prep.config import POOL_SECTION, check_unknown_keys, format_ids, require_key
from autosqa.datagen.noise_prep.types import NoiseClip, NoiseSourceBase, SourceContext

__all__ = ["CsvDirSource", "build_sources"]

FIELDS = ("clip_id", "path", "label", "category", "group_id", "label_id")
REQUIRED = ("clip_id", "path", "label")


@NOISE_SOURCES.register("csv_dir")
class CsvDirSource(NoiseSourceBase):
    """A directory of audio files described by one CSV table (see the module docstring)."""

    name = "csv_dir"

    def __init__(self, root: Path, table: Path, columns: Mapping[str, str] | None = None, *, name: str | None = None):
        super().__init__(root, name=name)
        self.table = Path(table)
        self.columns = {f: f for f in FIELDS}
        for field, column in (columns or {}).items():
            if field not in FIELDS:
                raise ConfigError(f"unknown column mapping '{field}'; fields are {list(FIELDS)}")
            if not isinstance(column, str) or not column:
                raise ConfigError(f"column name for '{field}' must be a non-empty string")
            self.columns[field] = column

    @classmethod
    def from_config(cls, entry: Mapping[str, Any], ctx: SourceContext) -> CsvDirSource:
        check_unknown_keys(entry, ("use", "name", "root", "table", "columns"), where=ctx.where)
        root = ctx.resolve_root(entry)
        table = resolve_path(require_key(entry, "table", where=ctx.where, type_=str), root, key=f"{ctx.where}.table")
        columns = entry.get("columns")
        if columns is not None and not isinstance(columns, Mapping):
            raise ConfigError("columns must be a mapping field -> CSV column", path=f"{ctx.where}.columns")
        name = entry.get("name")
        if name is not None and (not isinstance(name, str) or not name):
            raise ConfigError("name must be a non-empty string", path=f"{ctx.where}.name")
        return cls(root, table, columns, name=name)

    def external_files(self) -> dict[str, Path]:
        return {"table": self.table}

    def clips(self) -> Iterator[NoiseClip]:
        if not self.table.is_file():
            raise ContractError(f"noise source '{self.name}': table not found: {self.table}")
        with self.table.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames or []
            missing = [self.columns[f] for f in REQUIRED if self.columns[f] not in header]
            if missing:
                raise ContractError(
                    f"noise source '{self.name}': {self.table} lacks required column(s) {missing}; header is {header}"
                )
            present = {f: self.columns[f] for f in FIELDS if self.columns[f] in header}
            rows = list(reader)
        bad = [f"row {i} ({r.get(present['clip_id']) or '?'}): empty {f}" for i, r in enumerate(rows, 2)
               for f in REQUIRED if not (r.get(present[f]) or "").strip()]
        if bad:
            raise ContractError(f"noise source '{self.name}': {len(bad)} row(s) with empty required cells: {format_ids(bad)}")
        for r in rows:
            values = {f: (r[c].strip() or None) for f, c in present.items()}
            extra = {c: v for c, v in r.items() if c not in present.values() and c is not None}
            yield NoiseClip(
                clip_id=values["clip_id"],
                path=values["path"],
                label=values["label"],
                category=values.get("category"),
                group_id=values.get("group_id"),
                label_id=values.get("label_id"),
                extra=extra,
            )


def build_sources(section: Mapping[str, Any], *, run_dir: Path, config_dir: Path) -> list[Any]:
    """Instantiate every entry of ``noise_prep.pool.sources`` through ``NOISE_SOURCES``.

    Each entry is a mapping with ``use`` (a registry spec) and the keys that
    source needs; the registered class builds itself with
    ``from_config(entry, ctx)``. Source names must be unique (give a second
    ``csv_dir`` source a ``name``).
    """
    entries = require_key(section, "sources", where=POOL_SECTION, type_=list)
    if not entries:
        raise ConfigError("at least one noise source is required", path=f"{POOL_SECTION}.sources")
    sources: list[Any] = []
    names: dict[str, int] = {}
    for i, entry in enumerate(entries):
        where = f"{POOL_SECTION}.sources[{i}]"
        if not isinstance(entry, Mapping):
            raise ConfigError(f"expected a mapping with 'use', got {type(entry).__name__}", path=where)
        use = require_key(entry, "use", where=where, type_=str)
        cls = NOISE_SOURCES.get(use)
        factory = getattr(cls, "from_config", None)
        if factory is None:
            raise ConfigError(f"noise source '{use}' has no from_config(entry, ctx) class method", path=f"{where}.use")
        ctx = SourceContext(run_dir=Path(run_dir), config_dir=Path(config_dir), section=section, where=where)
        source = factory(entry, ctx)
        if source.name in names:
            raise ConfigError(
                f"noise source name '{source.name}' is also used by sources[{names[source.name]}]; "
                "set a distinct 'name' on one of them",
                path=where,
            )
        names[source.name] = i
        sources.append(source)
    return sources
