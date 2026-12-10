"""Content hashing shared by fingerprints, record identities and file checksums.

Everything here is deterministic across processes, platforms and Python
versions: objects are serialised to *canonical JSON* (sorted keys, no
whitespace, UTF-8, no NaN/Infinity) before hashing, so two logically equal
objects always yield the same digest.

Three hash families are used by the pipeline:

* ``hash_obj`` / ``record_hash`` -- BLAKE2b over canonical JSON; identifies the
  *content* of a record or configuration section.
* ``combine`` -- BLAKE2b over a list of strings; builds step fingerprints and
  record ids out of other hashes (see :mod:`autosqa.core.step`).
* ``sha256_file`` -- streaming SHA-256 of a file on disk; used for the
  ``records.jsonl`` checksums stored in step sidecars.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import PurePath
from typing import Any

import numpy as np

_CHUNK_SIZE = 1 << 20  # 1 MiB
_SEPARATOR = "\x1f"  # ASCII unit separator: never appears in a hex digest or a step name


def _default(obj: Any) -> Any:
    """``json.dumps`` fallback: paths become strings, numpy scalars become Python scalars.

    Anything else (sets, arrays, custom objects) raises ``TypeError`` so that an
    unhashable value is an explicit error rather than a silently unstable hash.
    """
    if isinstance(obj, PurePath):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"object of type {type(obj).__name__} cannot be canonicalised for hashing")


def canonical_json(obj: Any) -> str:
    """Serialise ``obj`` to canonical JSON (sorted keys, compact, UTF-8, no NaN)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_default,
    )


def blake2b_hex(data: bytes | str, digest_size: int = 16) -> str:
    """Hex BLAKE2b digest of ``data`` (strings are UTF-8 encoded first)."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.blake2b(data, digest_size=digest_size).hexdigest()


def hash_obj(obj: Any) -> str:
    """Content hash of any JSON-serialisable object via :func:`canonical_json`."""
    return blake2b_hex(canonical_json(obj))


def record_hash(rec: Mapping[str, Any]) -> str:
    """Content hash of a record, ignoring every top-level key that starts with ``_``.

    Underscore keys (``_hash``, ``_rid``) are bookkeeping written by the
    pipeline itself; excluding them makes the hash a function of the record's
    payload only, so ``record_hash(rec)`` can be stored inside ``rec["_hash"]``.
    """
    payload = {k: v for k, v in rec.items() if not (isinstance(k, str) and k.startswith("_"))}
    return hash_obj(payload)


def sha256_file(path: str | PurePath) -> str:
    """Streaming hex SHA-256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def combine(*parts: str) -> str:
    """Hash a sequence of strings into one digest.

    Parts are joined with an ASCII unit separator before hashing, so
    ``combine("a", "bc") != combine("ab", "c")``. Used for step fingerprints
    and record ids.
    """
    for part in parts:
        if not isinstance(part, str):
            raise TypeError(f"combine() takes strings only, got {type(part).__name__}")
    return blake2b_hex(_SEPARATOR.join(parts))
