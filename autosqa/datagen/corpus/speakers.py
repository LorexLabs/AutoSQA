"""Metadata tables joined into clip records: the ``METADATA_TABLES`` registry and the join.

A corpus can carry extra per-clip or per-speaker columns in a table:
``metadata_csv: {path, key, format, max_missing}`` in the corpus file, or a
table the corpus source itself knows about (LibriSpeech's ``SPEAKERS.TXT``,
MLS's ``metainfo.txt``; see :meth:`CorpusSource.metadata_tables`). ``format``
names a parser of :data:`METADATA_TABLES`::

    @METADATA_TABLES.register("my_table")
    def parse_my_table(path: Path, key: str) -> dict[str, dict[str, Any]]:
        ...  # {key_value: {column: value, ...}}

``key`` is the clip field the table joins on (``file_id`` or a meta field
such as ``speaker``); for the ``csv`` built-in it is also the column that
holds the key. Two pipe-delimited formats are registered by the sources that
ship them: ``librispeech_speakers`` (:mod:`.sources.librispeech`) and
``mls_metainfo`` (:mod:`.sources.mls_hf`). Any format can be used from any
corpus file, so a ``local_dir`` corpus of MLS audio can join ``metainfo.txt``
with ``format: mls_metainfo``.

:func:`join_metadata` is the one place a table is merged (all formats, all
sources): a clip whose key has no row gets no new columns, the clips without
a row are counted, printed in the scan summary and gated by
``max_missing`` (fraction of clips; package default ``0``: any miss is an
error listing the ids).
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, ContractError, RegistryError
from autosqa.core.registry import Registry
from autosqa.datagen.corpus.config import MetadataCsv
from autosqa.datagen.corpus.manifest import CORE_FIELDS, ClipRecord, format_id_list

__all__ = [
    "GENDERS",
    "METADATA_TABLES",
    "MetadataParser",
    "join_metadata",
    "load_metadata_table",
    "merge_metadata",
    "pipe_rows",
    "read_metadata_csv",
]

GENDERS = ("M", "F")
MetadataParser = Callable[[Path, str], dict[str, dict[str, Any]]]
#: ``format`` -> parser ``(path, key) -> {key_value: {column: value}}``. ``csv`` is built in; the corpus sources
#: register ``librispeech_speakers`` and ``mls_metainfo``.
METADATA_TABLES: Registry[MetadataParser] = Registry("metadata_table")


def pipe_rows(path: Path, comment_prefix: str | None) -> Iterator[tuple[int, list[str]]]:
    """``(line_no, stripped fields)`` of every non-blank line of a ``|``-delimited table."""
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            if comment_prefix and line.startswith(comment_prefix):
                continue
            yield line_no, [p.strip() for p in line.rstrip("\n").split("|")]


@METADATA_TABLES.register("csv")
def read_metadata_csv(path: str | Path, key: str) -> dict[str, dict[str, Any]]:
    """A CSV with a ``key`` column -> ``{key_value: {other columns}}``; duplicate keys are an error."""
    path = Path(path)
    if not path.is_file():
        raise ContractError(f"metadata CSV not found: {path}")
    out: dict[str, dict[str, Any]] = {}
    dups: list[str] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or key not in reader.fieldnames:
            raise ContractError(f"{path}: no column '{key}' (columns: {reader.fieldnames})")
        for row_no, row in enumerate(reader, 2):
            k = row[key]
            if k is None or not str(k).strip():
                raise ContractError(f"{path}: row {row_no} has an empty '{key}' value")
            if k in out:
                dups.append(k)
                continue
            out[k] = {c: v for c, v in row.items() if c != key}
    if dups:
        raise ContractError(f"{path}: duplicate '{key}' value(s): {format_id_list(sorted(set(dups)))}")
    return out


def load_metadata_table(spec: MetadataCsv) -> dict[str, dict[str, Any]]:
    """Parse ``spec.path`` with the ``METADATA_TABLES`` parser named by ``spec.format``."""
    try:
        parser = METADATA_TABLES.get(spec.format)
    except RegistryError as exc:
        raise ConfigError(str(exc), path="metadata_csv.format") from None
    if not callable(parser):
        raise ConfigError(f"metadata table format {spec.format!r} resolved to {parser!r}, which is not callable", path="metadata_csv.format")
    table = parser(Path(spec.path), spec.key)
    if not isinstance(table, dict) or not all(isinstance(k, str) and isinstance(v, dict) for k, v in table.items()):
        raise ContractError(f"metadata table parser {spec.format!r} must return {{key: {{column: value}}}}, got {type(table).__name__}")
    return table


def merge_metadata(
    clips: Sequence[ClipRecord], table: dict[str, dict[str, Any]], key: str, *, what: str = "metadata table"
) -> tuple[int, list[str]]:
    """Merge table columns into ``clip.meta`` by joining on ``key``; returns ``(n_joined, ids_without_row)``.

    A clip lacking the join key is an error (listing the ids); a column that
    already exists in the clip's meta is an error too, so a table can never
    silently overwrite what the source knew.
    """
    if key not in CORE_FIELDS:
        missing = [c.file_id for c in clips if key not in c.meta]
        if missing:
            raise ContractError(
                f"{what}: join key '{key}' is neither a core field nor present in meta for "
                f"{len(missing)} clip(s): {format_id_list(missing)}"
            )
    joined = 0
    without: list[str] = []
    clashes: list[str] = []
    for clip in clips:
        value = clip.file_id if key == "file_id" else (getattr(clip, key) if key in CORE_FIELDS else clip.meta[key])
        row = table.get(str(value))
        if row is None:
            without.append(clip.file_id)
            continue
        for col, val in row.items():
            if col in CORE_FIELDS:
                raise ContractError(f"{what}: column '{col}' would overwrite a core clip field")
            if col in clip.meta:
                clashes.append(f"{clip.file_id}:{col}")
                continue
            clip.meta[col] = val
        joined += 1
    if clashes:
        raise ContractError(
            f"{what}: {len(clashes)} column(s) already present in the clip metadata (clip:column): "
            f"{format_id_list(clashes)}"
        )
    return joined, without


def join_metadata(clips: Sequence[ClipRecord], spec: MetadataCsv, *, what: str) -> tuple[str, float]:
    """Load ``spec`` and merge it into ``clips``; gate the clips without a row by ``spec.max_missing``.

    Returns the note the scan summary prints and the fraction of clips
    without a row (what the gate measured). Raises :class:`ContractError`
    listing the ids when that fraction exceeds ``max_missing``.
    """
    label = f"{what}: {spec.format} table {spec.path}"
    table = load_metadata_table(spec)
    joined, without = merge_metadata(clips, table, spec.key, what=label)
    n = len(clips)
    fraction = len(without) / n if n else 0.0
    if without and fraction > spec.max_missing:
        raise ContractError(
            f"{label}: {len(without)} of {n} clip(s) ({fraction:.2%}) have no row for their '{spec.key}' "
            f"(tolerated fraction max_missing = {spec.max_missing:.2%}): {format_id_list(without)}. "
            "Fix the table, or raise max_missing (declare the table under metadata_csv to set it)"
        )
    return (
        f"{spec.format} table {spec.path.name}: {len(table)} rows, joined on '{spec.key}' for {joined} clip(s); "
        f"{len(without)} clip(s) ({fraction:.2%}) have no row (columns absent for them; max_missing {spec.max_missing:.2%})",
        fraction,
    )
