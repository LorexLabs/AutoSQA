"""``CorpusSource``: how a clean corpus on disk becomes clip records.

A corpus source knows one on-disk layout. It yields :class:`ClipRecord`
objects from metadata (probing each file's duration with ``soundfile``) and,
when it knows where the audio comes from, can materialise missing files.
A source that already knows every duration from a table sets
``needs_audio_root = False``: it is scanned without any audio on disk, and
its ``fetch()`` downloads only the clips that the filtering kept::

    from autosqa.core.registry import CORPUS_SOURCES
    from autosqa.datagen.corpus.sources.base import CorpusSource

    @CORPUS_SOURCES.register("my_layout")
    class MyLayout(CorpusSource):
        name = "my_layout"
        option_keys = frozenset({"subsets"})       # extra keys allowed in the corpus YAML

        def scan(self, cfg):
            for path in sorted(cfg.audio_root.glob("*/*.wav")):
                rel = path.relative_to(cfg.audio_root).as_posix()
                yield ClipRecord(file_id=rel[:-4], audio_path=rel,
                                 duration=probe_duration(path), meta={"speaker": rel.split("/")[0]})

``local_dir`` is the reference implementation; ``librispeech`` and ``mls_hf``
add a fixed layout, speaker tables and a ``fetch``. Everything that a
particular source needs beyond the generic corpus keys is a *source option*
(a top-level key of the corpus YAML) declared in ``option_keys`` /
``required_options`` and validated in :meth:`CorpusSource.validate_options`;
an unknown key is a configuration error, never ignored.

:func:`scan_corpus` is the driver every scan goes through: it validates the
configuration, runs the source, sorts the records by file id, refuses
duplicate ids, joins every metadata table -- the ones the source ships
(:meth:`CorpusSource.metadata_tables`) and the corpus file's
``metadata_csv`` -- through :func:`~autosqa.datagen.corpus.speakers.join_metadata`
(one gated join for every format: clips without a row are counted, printed
and refused above ``max_missing``), and collects the notes for the step
summary.
"""

from __future__ import annotations

import contextlib
import os
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from autosqa.core.errors import ContractError, RegistryError
from autosqa.core.registry import CORPUS_SOURCES
from autosqa.datagen.corpus.config import CorpusConfig, MetadataCsv
from autosqa.datagen.corpus.manifest import ClipRecord, format_id_list, total_hours
from autosqa.datagen.corpus.speakers import join_metadata

__all__ = [
    "USER_AGENT",
    "CorpusSource",
    "ScanResult",
    "atomic_write_bytes",
    "fetch_url",
    "get_source",
    "probe_duration",
    "probe_durations",
    "scan_corpus",
    "stream_url",
]

USER_AGENT = "autosqa-corpus/1.0"
_LOCAL_DIR_KEYS = ("include", "file_id", "speaker")


class CorpusSource:
    """Base class of every corpus source (see the module docstring)."""

    name: ClassVar[str] = ""
    #: Top-level corpus YAML keys this source accepts beyond the generic ones.
    option_keys: ClassVar[frozenset[str]] = frozenset()
    #: Subset of ``option_keys`` that must be present.
    required_options: ClassVar[frozenset[str]] = frozenset()
    #: Whether ``include`` / ``file_id`` / ``speaker`` apply (only for directory scanners).
    uses_local_dir_keys: ClassVar[bool] = False
    #: Whether ``audio_root`` must exist when the corpus is scanned. ``False`` for a source that builds its
    #: records from metadata alone (ids and durations known in advance) and whose ``fetch()`` downloads only
    #: the clips that survive filtering: such a corpus can be scanned, scored and filtered before its audio
    #: (or even its ``audio_root``) exists. ``corpus fetch`` verifies every selected file afterwards.
    needs_audio_root: ClassVar[bool] = True

    def __init__(self) -> None:
        self.notes: list[str] = []

    # -- configuration ---------------------------------------------------------------

    def validate(self, cfg: CorpusConfig) -> None:
        """Generic key checks, then :meth:`validate_options`."""
        unknown = sorted(k for k in cfg.options if k not in self.option_keys)
        if unknown:
            allowed = ", ".join(sorted(self.option_keys)) or "(none)"
            raise cfg.error(f"unknown key(s) {unknown} for corpus source '{self.name}'; allowed source options: {allowed}")
        missing = sorted(k for k in self.required_options if k not in cfg.options)
        if missing:
            raise cfg.error(f"corpus source '{self.name}' requires the key(s) {missing}", missing[0])
        present = [k for k in _LOCAL_DIR_KEYS if getattr(cfg, k if k != "speaker" else "speaker_regex") is not None]
        if not self.uses_local_dir_keys and present:
            raise cfg.error(
                f"key(s) {present} only apply to directory scanners such as 'local_dir'; corpus source "
                f"'{self.name}' has a fixed layout",
                present[0],
            )
        self.validate_options(cfg)

    def validate_options(self, cfg: CorpusConfig) -> None:
        """Check the source options (types, files that must exist). Optional."""

    def external_files(self, cfg: CorpusConfig) -> dict[str, Path]:
        """Files (beyond the corpus YAML) whose content determines the scan output, for fingerprinting."""
        return {}

    def metadata_tables(self, cfg: CorpusConfig) -> Sequence[MetadataCsv]:
        """Tables shipped with the corpus that :func:`scan_corpus` joins into ``meta`` (speaker tables). Optional.

        They go through the same join as ``metadata_csv`` with ``max_missing = 0``: a
        table the corpus ships is expected to cover every clip. To tolerate
        gaps, disable the source's table and declare it under ``metadata_csv``
        with a ``max_missing`` of your choice.
        """
        return []

    # -- work --------------------------------------------------------------------------

    def scan(self, cfg: CorpusConfig) -> Iterator[ClipRecord]:
        """Yield every clip of the corpus (metadata only; durations probed from the audio headers)."""
        raise NotImplementedError(f"corpus source '{self.name}' must implement scan()")

    def fetch(self, cfg: CorpusConfig, recs: Sequence[ClipRecord]) -> None:
        """Materialise the audio of ``recs`` under ``cfg.audio_root``."""
        raise ContractError(
            f"corpus source '{self.name}' cannot fetch audio; put the files under {cfg.audio_root} yourself"
        )

    def note(self, text: str) -> None:
        self.notes.append(text)


def get_source(spec: str) -> CorpusSource:
    """Resolve a ``source:`` value to a fresh :class:`CorpusSource` instance."""
    try:
        obj = CORPUS_SOURCES.get(spec)
    except RegistryError as exc:
        raise ContractError(str(exc)) from None
    if isinstance(obj, type) and issubclass(obj, CorpusSource):
        return obj()
    if isinstance(obj, CorpusSource):
        return obj
    raise ContractError(f"corpus source {spec!r} resolved to {obj!r}, which is not a CorpusSource class")


# -- probing ---------------------------------------------------------------------------


def probe_duration(path: str | Path) -> float:
    """Duration in seconds from the audio header (no decoding)."""
    import soundfile as sf

    try:
        info = sf.info(str(path))
    except Exception as exc:  # soundfile raises RuntimeError/LibsndfileError for unreadable files
        raise ContractError(f"cannot read audio header of {path}: {exc}") from None
    if info.samplerate <= 0:
        raise ContractError(f"{path}: invalid sample rate {info.samplerate}")
    return info.frames / float(info.samplerate)


def probe_durations(paths: Mapping[str, Path]) -> dict[str, float]:
    """Durations for ``{file_id: path}``; one error listing every missing or unreadable file."""
    out: dict[str, float] = {}
    failures: list[str] = []
    for file_id, path in paths.items():
        if not Path(path).is_file():
            failures.append(f"{file_id} (missing: {path})")
            continue
        try:
            out[file_id] = probe_duration(path)
        except ContractError as exc:
            failures.append(f"{file_id} ({exc})")
    if failures:
        raise ContractError(f"{len(failures)} audio file(s) missing or unreadable: {format_id_list(failures)}")
    return out


# -- the scan driver ---------------------------------------------------------------------


class ScanResult:
    """Records plus the numbers the step summary prints.

    ``metadata_missing`` is the fraction of clips without a row of the
    corpus's own ``metadata_csv`` table (``None`` when it declares none): the
    value its ``max_missing`` gate measured.
    """

    def __init__(self, clips: list[ClipRecord], notes: list[str], metadata_missing: float | None = None):
        self.clips = clips
        self.notes = notes
        self.metadata_missing = metadata_missing

    @property
    def hours(self) -> float:
        return total_hours(self.clips)


def scan_corpus(cfg: CorpusConfig, source: CorpusSource | None = None) -> ScanResult:
    source = source or get_source(cfg.source)
    source.validate(cfg)
    source.notes = []
    if source.needs_audio_root and not cfg.audio_root.is_dir():
        raise cfg.error(f"audio_root is not a directory: {cfg.audio_root}", "audio_root")
    clips = list(source.scan(cfg))
    clips.sort(key=lambda c: c.file_id)
    seen: dict[str, str] = {}
    dups: list[str] = []
    for clip in clips:
        if clip.file_id in seen:
            dups.append(f"{clip.file_id} ({seen[clip.file_id]} and {clip.audio_path})")
        else:
            seen[clip.file_id] = clip.audio_path
    if dups:
        raise ContractError(
            f"corpus {cfg.code}: {len(dups)} duplicate file_id(s) -- choose a file_id rule that is unique "
            f"over the tree: {format_id_list(dups)}"
        )
    if not clips:
        where = f"under {cfg.audio_root}" if source.needs_audio_root else f"(source '{source.name}')"
        raise ContractError(f"corpus {cfg.code}: the scan found no clips {where}")
    notes = list(source.notes)
    metadata_missing: float | None = None
    for spec in source.metadata_tables(cfg):
        notes.append(join_metadata(clips, spec, what=f"corpus {cfg.code}")[0])
    if cfg.metadata_csv is not None:
        note, metadata_missing = join_metadata(clips, cfg.metadata_csv, what=f"corpus {cfg.code}")
        notes.append(note)
    return ScanResult(clips, notes, metadata_missing)


# -- network helpers shared by fetching sources -------------------------------------------


def fetch_url(url: str, *, timeout: float = 180.0) -> bytes | None:
    """Download ``url`` fully; ``None`` when the server says 404 (or a ``file://`` path is absent)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (scheme comes from config)
            return resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise ContractError(f"download failed: HTTP {exc.code} for {url}") from None
    except urllib.error.URLError as exc:
        if url.startswith("file:") and isinstance(exc.reason, FileNotFoundError):
            return None
        raise ContractError(f"download failed for {url}: {exc.reason}") from None


@contextlib.contextmanager
def stream_url(url: str, *, timeout: float = 180.0) -> Iterator[Any]:
    """Open ``url`` for streaming reads (used with ``tarfile.open(mode='r|gz')``)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)  # noqa: S310
    except urllib.error.HTTPError as exc:
        raise ContractError(f"download failed: HTTP {exc.code} for {url}") from None
    except urllib.error.URLError as exc:
        raise ContractError(f"download failed for {url}: {exc.reason}") from None
    try:
        yield resp
    finally:
        resp.close()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write through ``<path>.tmp`` and rename, so a killed job never leaves a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
