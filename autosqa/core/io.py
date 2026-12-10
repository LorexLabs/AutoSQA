"""Atomic file writes.

Every file that a later run reads (``run.yaml``, ``_step.json``,
``records.jsonl``, compacted progress files) is written through these helpers:
the data goes to ``<path>.tmp.<pid>`` in the same directory, is fsynced, and is
then renamed over the destination with ``os.replace``. A reader therefore sees
either the old complete file or the new complete file, never a torn one.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any


def fsync_dir(path: Path) -> None:
    """Flush a directory entry to disk (best effort; not every platform supports it)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextmanager
def atomic_open(path: str | Path, mode: str = "w", *, encoding: str | None = "utf-8") -> Iterator[IO[Any]]:
    """Open ``path`` for writing through a temporary file that is renamed on success.

    On any exception inside the ``with`` block the temporary file is removed and
    the destination is left untouched.
    """
    path = Path(path)
    if "r" in mode or "a" in mode or "+" in mode:
        raise ValueError(f"atomic_open() only supports write modes, got {mode!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    kwargs: dict[str, Any] = {} if "b" in mode else {"encoding": encoding, "newline": "\n"}
    fh = open(tmp, mode, **kwargs)
    try:
        yield fh
        fh.flush()
        os.fsync(fh.fileno())
    except BaseException:
        fh.close()
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    fh.close()
    os.replace(tmp, path)
    fsync_dir(path.parent)


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    with atomic_open(path, "wb") as fh:
        fh.write(data)


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> None:
    with atomic_open(path, "w", encoding=encoding) as fh:
        fh.write(text)


def atomic_write_json(path: str | Path, obj: Any, *, indent: int | None = 2) -> None:
    """Write ``obj`` as UTF-8 JSON (human-readable by default) atomically."""
    text = json.dumps(obj, indent=indent, ensure_ascii=False, sort_keys=indent is not None)
    atomic_write_text(path, text + "\n")
