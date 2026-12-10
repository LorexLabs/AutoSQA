"""The corpus manifest: the one schema every clean-speech record passes through.

A *manifest* lists the clips of one corpus. It is the contract between corpus
scanning/filtering and everything downstream (planning, injection, labeling,
dataset building), and it is deliberately small so that it can be written by
hand or by any script -- no code of this package is needed to produce one::

    {
      "code": "KOR1",                       # corpus code, ^[A-Za-z0-9]+$
      "language": "ko",
      "audio_root": "/data/korean",         # absolute, or relative to the manifest file; ${VAR} is expanded when used
      "audio": {"sample_rate": 16000, "mono": true},   # optional: what later stages enforce
      "clips": [
        {"file_id": "spk1/a001", "audio_path": "spk1/a001.wav", "duration": 3.21,
         "meta": {"speaker": "spk1", "gender": "F", "transcript": "..."}},
        ...
      ]
    }

Only ``file_id``, ``audio_path`` and ``duration`` are required per clip
(:class:`ClipRecord`); ``meta`` is free-form and carries whatever the source
knows (speaker, gender, transcript, subset, book, ...). ``audio_path`` is
relative to ``audio_root`` (absolute paths are allowed). File ids must be
unique within a manifest.

Files live at ``<run>/manifests/<CODE>.json`` with a ``<CODE>.json.sha256``
sidecar (``sha256sum`` format). :func:`read_manifest` verifies the sidecar
when it exists and refuses a manifest that does not match it; a hand-written
manifest without a sidecar is accepted as is.

Step records are the *flat* form of a clip (:meth:`ClipRecord.flat`): the
three core fields plus every ``meta`` key at the top level, so that a rule or
a later step reads ``rec["gender"]`` rather than ``rec["meta"]["gender"]``.
A meta key may therefore not be named like a core field.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.core.hashing import sha256_file
from autosqa.core.ids import validate_corpus_code
from autosqa.core.io import atomic_open, atomic_write_text

__all__ = [
    "CORE_FIELDS",
    "SHA256_SUFFIX",
    "ClipRecord",
    "Manifest",
    "format_id_list",
    "read_manifest",
    "sha256_sidecar",
    "total_hours",
    "write_manifest",
]

#: Per-clip fields that are not ``meta``.
CORE_FIELDS = ("file_id", "audio_path", "duration")
SHA256_SUFFIX = ".sha256"
#: How many offending ids an error message lists before summarising.
_LIST_LIMIT = 20


def format_id_list(ids: Iterable[Any], limit: int = _LIST_LIMIT) -> str:
    """``"a, b, c"`` or ``"a, b, ... (+N more, 23 in total)"`` for error messages."""
    items = [str(x) for x in ids]
    if len(items) <= limit:
        return ", ".join(items)
    return f"{', '.join(items[:limit])}, ... (+{len(items) - limit} more, {len(items)} in total)"


@dataclass
class ClipRecord:
    """One clean clip: the three required fields plus free-form ``meta``."""

    file_id: str
    audio_path: str
    duration: float
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.file_id, str) or not self.file_id:
            raise ContractError(f"clip record: file_id must be a non-empty string, got {self.file_id!r}")
        if not isinstance(self.audio_path, str) or not self.audio_path:
            raise ContractError(f"clip '{self.file_id}': audio_path must be a non-empty string, got {self.audio_path!r}")
        if isinstance(self.duration, bool) or not isinstance(self.duration, (int, float)):
            raise ContractError(f"clip '{self.file_id}': duration must be a number, got {self.duration!r}")
        if math.isnan(self.duration) or self.duration < 0:
            raise ContractError(f"clip '{self.file_id}': duration must be >= 0, got {self.duration!r}")
        self.duration = float(self.duration)
        if not isinstance(self.meta, Mapping):
            raise ContractError(f"clip '{self.file_id}': meta must be a mapping, got {type(self.meta).__name__}")
        self.meta = dict(self.meta)
        clash = sorted(k for k in self.meta if k in CORE_FIELDS)
        if clash:
            raise ContractError(f"clip '{self.file_id}': meta may not use the core field name(s) {clash}")

    def to_dict(self) -> dict[str, Any]:
        return {"file_id": self.file_id, "audio_path": self.audio_path, "duration": self.duration, "meta": dict(self.meta)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], where: str = "clip") -> ClipRecord:
        if not isinstance(d, Mapping):
            raise ContractError(f"{where}: expected a mapping, got {type(d).__name__}")
        missing = [k for k in CORE_FIELDS if k not in d]
        if missing:
            raise ContractError(f"{where}: missing required field(s) {missing}")
        extra = sorted(k for k in d if k not in CORE_FIELDS and k != "meta")
        if extra:
            raise ContractError(
                f"{where}: unexpected field(s) {extra}; per-clip fields are {list(CORE_FIELDS)} and 'meta'"
            )
        meta = d.get("meta") or {}
        return cls(file_id=d["file_id"], audio_path=d["audio_path"], duration=d["duration"], meta=meta)

    def flat(self) -> dict[str, Any]:
        """The step-record form: core fields and ``meta`` keys side by side."""
        return {"file_id": self.file_id, "audio_path": self.audio_path, "duration": self.duration, **self.meta}

    @classmethod
    def from_flat(cls, row: Mapping[str, Any]) -> ClipRecord:
        """Inverse of :meth:`flat`; keys starting with ``_`` (pipeline bookkeeping) are dropped."""
        missing = [k for k in CORE_FIELDS if k not in row]
        if missing:
            raise ContractError(f"flat clip record lacks required field(s) {missing}: {dict(row)!r}"[:300])
        meta = {k: v for k, v in row.items() if k not in CORE_FIELDS and not (isinstance(k, str) and k.startswith("_"))}
        return cls(file_id=row["file_id"], audio_path=row["audio_path"], duration=row["duration"], meta=meta)


def total_hours(clips: Iterable[ClipRecord]) -> float:
    return sum(c.duration for c in clips) / 3600.0


@dataclass
class Manifest:
    """A corpus manifest as read from or written to ``manifests/<CODE>.json``."""

    code: str
    language: str
    audio_root: str
    clips: list[ClipRecord]
    audio: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        try:
            validate_corpus_code(self.code)
        except ContractError as exc:
            raise ContractError(f"manifest: {exc}") from None
        if not isinstance(self.language, str) or not self.language:
            raise ContractError(f"manifest {self.code}: language must be a non-empty string, got {self.language!r}")
        if not isinstance(self.audio_root, str) or not self.audio_root:
            raise ContractError(f"manifest {self.code}: audio_root must be a non-empty string")
        seen: dict[str, int] = {}
        dups: list[str] = []
        for i, clip in enumerate(self.clips):
            if not isinstance(clip, ClipRecord):
                raise ContractError(f"manifest {self.code}: clips[{i}] is not a ClipRecord")
            if clip.file_id in seen:
                dups.append(clip.file_id)
            seen.setdefault(clip.file_id, i)
        if dups:
            raise ContractError(f"manifest {self.code}: duplicate file_id(s): {format_id_list(sorted(set(dups)))}")

    @property
    def hours(self) -> float:
        return total_hours(self.clips)

    def resolve_root(self, base: Path | None = None) -> Path:
        """``audio_root`` with environment variables expanded; a relative root is taken from ``base`` (the manifest's directory)."""
        from autosqa.core.config import resolve_path

        return resolve_path(self.audio_root, base, key="audio_root", source=f"manifest {self.code}")

    def resolve_audio(self, clip: ClipRecord, base: Path | None = None) -> Path:
        """Absolute audio path of ``clip``; a relative ``audio_root`` is taken from ``base``."""
        root = self.resolve_root(base)
        path = Path(clip.audio_path)
        return path if path.is_absolute() else root / path

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "language": self.language, "audio_root": self.audio_root}
        if self.audio is not None:
            out["audio"] = dict(self.audio)
        out["clips"] = [c.to_dict() for c in self.clips]
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], where: str = "manifest") -> Manifest:
        if not isinstance(d, Mapping):
            raise ContractError(f"{where}: expected a JSON object at the top level, got {type(d).__name__}")
        for key in ("code", "language", "audio_root", "clips"):
            if key not in d:
                raise ContractError(f"{where}: missing required key '{key}'")
        unknown = sorted(k for k in d if k not in {"code", "language", "audio_root", "clips", "audio"})
        if unknown:
            raise ContractError(f"{where}: unexpected top-level key(s) {unknown}")
        clips_raw = d["clips"]
        if not isinstance(clips_raw, list):
            raise ContractError(f"{where}: 'clips' must be a list, got {type(clips_raw).__name__}")
        audio = d.get("audio")
        if audio is not None and not isinstance(audio, Mapping):
            raise ContractError(f"{where}: 'audio' must be a mapping when present")
        clips = []
        problems: list[str] = []
        for i, raw in enumerate(clips_raw):
            try:
                clips.append(ClipRecord.from_dict(raw, where=f"clips[{i}]"))
            except ContractError as exc:
                problems.append(str(exc))
        if problems:
            raise ContractError(f"{where}: {len(problems)} invalid clip record(s): {format_id_list(problems, 5)}")
        return cls(code=str(d["code"]), language=str(d["language"]), audio_root=str(d["audio_root"]), clips=clips,
                   audio=dict(audio) if audio is not None else None)


def sha256_sidecar(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + SHA256_SUFFIX)


def write_manifest(path: str | Path, manifest: Manifest) -> str:
    """Write ``manifest`` as JSON plus its ``.sha256`` sidecar; returns the digest."""
    path = Path(path)
    with atomic_open(path, "w") as fh:
        fh.write(json.dumps(manifest.to_dict(), ensure_ascii=False, indent=1))
        fh.write("\n")
    digest = sha256_file(path)
    atomic_write_text(sha256_sidecar(path), f"{digest}  {path.name}\n")
    return digest


def read_manifest(path: str | Path, *, verify: bool = True) -> Manifest:
    """Read a manifest file; with ``verify`` the ``.sha256`` sidecar, when present, must match."""
    path = Path(path)
    if not path.is_file():
        raise ContractError(f"manifest not found: {path}")
    sidecar = sha256_sidecar(path)
    if verify and sidecar.is_file():
        recorded = sidecar.read_text(encoding="utf-8").split()[0] if sidecar.read_text(encoding="utf-8").split() else ""
        actual = sha256_file(path)
        if recorded != actual:
            raise ContractError(
                f"manifest {path} does not match its sidecar {sidecar.name} (recorded {recorded[:12]}, "
                f"on disk {actual[:12]}); the file was edited after it was written. Re-run the step that "
                "writes it, or delete the sidecar if the edit was intentional."
            )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ContractError(f"manifest {path} is not valid JSON: {exc}") from exc
    return Manifest.from_dict(data, where=f"manifest {path}")
