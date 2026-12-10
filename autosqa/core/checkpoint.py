"""Append-only JSONL progress files (``progress.jsonl``) with crash tolerance.

A :class:`RecordCheckpoint` records every finished output record of a step as
one JSON object per line, keyed by ``_rid`` (see :mod:`autosqa.core.step`).
The file is only ever appended to, so a crash can at most leave one torn line
at the very end. Reading tolerates exactly that torn last line: it is ignored
and, before the next append, the file is truncated back to the end of the
last complete line. Any earlier undecodable line means the file was damaged
by something other than a crash and raises :class:`CheckpointCorruptError`
with the line number.

Sharded jobs write ``progress.<shard>.jsonl`` side by side
(:meth:`RecordCheckpoint.shard`); :meth:`RecordCheckpoint.load_dir` merges
the plain file and every shard file into one mapping.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from autosqa.core.errors import CheckpointCorruptError, ContractError
from autosqa.core.io import atomic_open

__all__ = ["PROGRESS_FILE", "RecordCheckpoint"]

#: Name of the un-sharded progress file inside a step directory.
PROGRESS_FILE = "progress.jsonl"
_SHARD_GLOB = "progress.*.jsonl"


class RecordCheckpoint:
    """One append-only JSONL progress file.

    ``key`` names the field that identifies a record (``"_rid"`` by default).
    ``fsync_every`` bounds how many appends may sit unsynced in the OS cache;
    :meth:`extend` always fsyncs when it finishes.
    """

    def __init__(self, path: str | Path, key: str = "_rid", fsync_every: int = 1):
        if fsync_every < 1:
            raise ValueError("fsync_every must be >= 1")
        self.path = Path(path)
        self.key = key
        self.fsync_every = fsync_every
        self._records: dict[str, dict] = {}
        self._line_no: dict[str, int] = {}
        self._valid_end = 0  # byte offset just past the last complete line
        self._loaded = False
        self._fh: Any = None
        self._unsynced = 0

    # -- reading -----------------------------------------------------------------

    def load(self) -> dict[str, dict]:
        """Read the file and return ``{key: record}`` keeping the *last* record per key.

        A torn or undecodable final line is ignored. Any earlier bad line, a
        line that is not a JSON object, or a line without ``key`` raises
        :class:`CheckpointCorruptError`.
        """
        self.close()
        self._records = {}
        self._line_no = {}
        self._valid_end = 0
        self._loaded = True
        if not self.path.exists():
            return dict(self._records)
        with open(self.path, "rb") as fh:
            data = fh.read()
        size = len(data)
        pos = 0
        line_no = 0
        while pos < size:
            line_no += 1
            newline = data.find(b"\n", pos)
            if newline == -1:
                break  # unterminated final line: torn, ignored
            end = newline + 1
            raw = data[pos:newline]
            try:
                rec = json.loads(raw.decode("utf-8"))
            except ValueError as exc:
                if end >= size:
                    break  # undecodable final line: torn, ignored
                raise CheckpointCorruptError(self.path, line_no, f"undecodable line: {exc}") from None
            if not isinstance(rec, dict):
                raise CheckpointCorruptError(self.path, line_no, f"expected a JSON object, got {type(rec).__name__}")
            if self.key not in rec:
                raise CheckpointCorruptError(self.path, line_no, f"record lacks key field {self.key!r}")
            key = rec[self.key]
            self._records[key] = rec
            self._line_no[key] = line_no
            self._valid_end = end
            pos = end
        return dict(self._records)

    def keys(self) -> set[str]:
        """Keys present in the file (loaded on first use, updated by appends)."""
        self._ensure_loaded()
        return set(self._records)

    def records(self) -> dict[str, dict]:
        """``{key: record}`` as of the last load plus everything appended since."""
        self._ensure_loaded()
        return dict(self._records)

    def line_number(self, key: str) -> int | None:
        """1-based line of the record currently held for ``key`` (``None`` if unknown)."""
        return self._line_no.get(key)

    def __len__(self) -> int:
        self._ensure_loaded()
        return len(self._records)

    def __contains__(self, key: object) -> bool:
        self._ensure_loaded()
        return key in self._records

    # -- writing -----------------------------------------------------------------

    def append(self, rec: Mapping[str, Any]) -> None:
        """Append one record (must carry ``key``); flush; fsync every ``fsync_every`` appends."""
        line = self._encode(rec)
        self._ensure_open()
        self._fh.write(line)
        self._fh.flush()
        self._valid_end += len(line)
        key = rec[self.key]
        self._records[key] = dict(rec)
        self._line_no[key] = None  # unknown until the next load
        self._unsynced += 1
        if self._unsynced >= self.fsync_every:
            self.flush()

    def extend(self, recs: Iterable[Mapping[str, Any]]) -> None:
        """Append several records and fsync at the end."""
        for rec in recs:
            self.append(rec)
        self.flush()

    def flush(self) -> None:
        """fsync pending appends."""
        if self._fh is not None and self._unsynced:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._unsynced = 0

    def close(self) -> None:
        """fsync and close the file handle (idempotent)."""
        if self._fh is not None:
            try:
                self.flush()
            finally:
                self._fh.close()
                self._fh = None

    def compact(self) -> None:
        """Rewrite the file atomically with one line per key (last record wins).

        This is the only operation that rewrites history; :meth:`append` never does.
        """
        self._ensure_loaded()
        self.close()
        with atomic_open(self.path, "wb") as fh:
            for rec in self._records.values():
                fh.write(self._encode(rec))
        self._valid_end = self.path.stat().st_size
        self._line_no = {key: i for i, key in enumerate(self._records, 1)}

    def __enter__(self) -> RecordCheckpoint:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- sharding ----------------------------------------------------------------

    @classmethod
    def shard(cls, dir: str | Path, shard_id: str | int, key: str = "_rid", fsync_every: int = 1) -> RecordCheckpoint:
        """Checkpoint for shard ``shard_id`` of a step: ``<dir>/progress.<shard_id>.jsonl``."""
        shard_id = str(shard_id)
        if not shard_id or "/" in shard_id or "." in shard_id:
            raise ValueError(f"invalid shard id {shard_id!r}")
        return cls(Path(dir) / f"progress.{shard_id}.jsonl", key=key, fsync_every=fsync_every)

    @staticmethod
    def progress_files(dir: str | Path) -> list[Path]:
        """``progress.jsonl`` (if present) followed by every ``progress.*.jsonl`` shard, sorted."""
        dir = Path(dir)
        files = []
        if (dir / PROGRESS_FILE).exists():
            files.append(dir / PROGRESS_FILE)
        if dir.is_dir():
            files.extend(sorted(dir.glob(_SHARD_GLOB)))
        return files

    @classmethod
    def load_dir(cls, dir: str | Path, key: str = "_rid") -> dict[str, dict]:
        """Merge the plain progress file and all shard files of a step directory.

        The first file that holds a key wins; a later file may repeat a key only
        with an identical record, otherwise :class:`CheckpointCorruptError` names
        both files.
        """
        merged: dict[str, dict] = {}
        origin: dict[str, tuple[Path, int | None]] = {}
        for path in cls.progress_files(dir):
            cp = cls(path, key=key)
            for k, rec in cp.load().items():
                if k in merged:
                    if merged[k] != rec:
                        first_path, first_line = origin[k]
                        raise CheckpointCorruptError(
                            path,
                            cp.line_number(k) or 0,
                            f"record {k!r} differs from the one in {first_path} line {first_line}",
                        )
                    continue
                merged[k] = rec
                origin[k] = (path, cp.line_number(k))
        return merged

    # -- internals ---------------------------------------------------------------

    def _encode(self, rec: Mapping[str, Any]) -> bytes:
        if not isinstance(rec, Mapping):
            raise ContractError(f"checkpoint {self.path}: record must be a mapping, got {type(rec).__name__}")
        if self.key not in rec:
            raise ContractError(f"checkpoint {self.path}: record lacks key field {self.key!r}")
        if not isinstance(rec[self.key], str):
            raise ContractError(
                f"checkpoint {self.path}: key field {self.key!r} must be a string, got {type(rec[self.key]).__name__}"
            )
        return (json.dumps(dict(rec), ensure_ascii=False) + "\n").encode("utf-8")

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def _ensure_open(self) -> None:
        self._ensure_loaded()
        if self._fh is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > self._valid_end:
            os.truncate(self.path, self._valid_end)  # drop the torn tail found by load()
        self._fh = open(self.path, "ab")
