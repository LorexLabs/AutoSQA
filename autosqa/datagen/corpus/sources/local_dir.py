"""``local_dir``: any directory of audio files. The reference corpus source.

The corpus YAML says where the files are and how a file id is derived::

    code: KOR1
    language: ko
    source: local_dir
    audio_root: /data/korean
    include: ["**/*.wav", "**/*.flac"]      # globs under audio_root
    file_id: relpath                        # relpath | stem | regex:"..." | pyfunc:"pkg.mod:func"
    speaker: {regex: "^(?P<speaker>[^/]+)/"}            # optional; applied to the relative path
    metadata_csv: {path: speakers.csv, key: speaker}    # optional; columns merged into meta
    audio: {sample_rate: 16000, mono: true}

Files are visited in sorted order of their relative path, so two scans of the
same tree yield the same records. The file id must be unique over the tree
(``relpath`` guarantees it; ``stem`` and a regex may not -- duplicates are an
error). A ``speaker`` regex that does not match a file is an error listing
the files. ``fetch`` is a no-op: the audio is already where it must be.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from autosqa.core.errors import ContractError
from autosqa.core.registry import CORPUS_SOURCES
from autosqa.datagen.corpus.config import CorpusConfig
from autosqa.datagen.corpus.manifest import ClipRecord, format_id_list
from autosqa.datagen.corpus.sources.base import CorpusSource, probe_durations

__all__ = ["LocalDirSource"]


@CORPUS_SOURCES.register("local_dir")
class LocalDirSource(CorpusSource):
    name = "local_dir"
    uses_local_dir_keys = True

    def validate_options(self, cfg: CorpusConfig) -> None:
        if cfg.include is None:
            raise cfg.error("local_dir needs 'include': a list of glob patterns under audio_root", "include")
        if cfg.file_id is None:
            raise cfg.error(
                "local_dir needs 'file_id': relpath | stem | regex:\"(?P<file_id>...)\" | pyfunc:\"pkg.mod:func\"",
                "file_id",
            )

    def scan(self, cfg: CorpusConfig) -> Iterator[ClipRecord]:
        assert cfg.include is not None and cfg.file_id is not None
        root = cfg.audio_root
        files: set[Path] = set()
        for pattern in cfg.include:
            files.update(p for p in root.glob(pattern) if p.is_file())
        paths = sorted(files, key=lambda p: p.relative_to(root).as_posix())
        if not paths:
            raise cfg.error(f"no files match include={list(cfg.include)} under {root}", "include")

        ids: dict[str, Path] = {}
        speakers: dict[str, str] = {}
        id_failures: list[str] = []
        spk_failures: list[str] = []
        for path in paths:
            rel = path.relative_to(root).as_posix()
            try:
                fid = cfg.file_id(rel)
            except ContractError as exc:
                id_failures.append(f"{rel} ({exc})")
                continue
            if fid in ids:
                id_failures.append(f"duplicate file_id '{fid}': {ids[fid].relative_to(root).as_posix()} and {rel}")
                continue
            ids[fid] = path
            if cfg.speaker_regex is not None:
                m = cfg.speaker_regex.search(rel)
                if m is None or not m.group("speaker"):
                    spk_failures.append(rel)
                else:
                    speakers[fid] = m.group("speaker")
        if id_failures:
            raise ContractError(f"corpus {cfg.code}: file_id rule {cfg.file_id.spec!r} failed for {len(id_failures)} file(s): {format_id_list(id_failures)}")
        if spk_failures:
            raise ContractError(
                f"corpus {cfg.code}: speaker regex {cfg.speaker_regex.pattern!r} does not match "  # type: ignore[union-attr]
                f"{len(spk_failures)} file(s): {format_id_list(spk_failures)}"
            )

        durations = probe_durations(ids)
        self.note(f"{len(ids)} file(s) matched include={list(cfg.include)}")
        for fid, path in ids.items():
            meta = {"speaker": speakers[fid]} if fid in speakers else {}
            yield ClipRecord(file_id=fid, audio_path=path.relative_to(root).as_posix(), duration=durations[fid], meta=meta)

    def fetch(self, cfg: CorpusConfig, recs: Sequence[ClipRecord]) -> None:
        """No-op by design: a local directory is already materialised."""
        missing = [r.file_id for r in recs if not (cfg.audio_root / r.audio_path).is_file()]
        if missing:
            raise ContractError(
                f"corpus {cfg.code}: local_dir cannot download; {len(missing)} clip(s) are missing under "
                f"{cfg.audio_root}: {format_id_list(missing)}"
            )
