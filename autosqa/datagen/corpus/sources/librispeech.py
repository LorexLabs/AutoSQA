"""``librispeech``: the OpenSLR SLR12 layout, with transcripts, speaker table and streaming fetch.

Layout under ``audio_root`` (what the OpenSLR tarballs unpack to, minus the
top ``LibriSpeech/`` directory)::

    <subset>/<speaker>/<chapter>/<speaker>-<chapter>-<utt>.flac
    <subset>/<speaker>/<chapter>/<speaker>-<chapter>.trans.txt
    SPEAKERS.TXT

Corpus YAML options (top-level keys next to the generic ones)::

    subsets: [train-clean-100, train-clean-360, ...]   # required; OpenSLR subset names
    speakers_file: SPEAKERS.TXT     # optional; relative to audio_root; null = no gender/name columns
    openslr_url: https://openslr.org/resources/12       # optional; where fetch streams the tarballs from

``scan`` walks every ``*.trans.txt``, takes the
file ids and transcripts from it and requires the ``.flac`` next to it; a
listed clip without audio is an error. ``meta`` carries ``subset``,
``speaker``, ``chapter``, ``transcript`` and, from ``SPEAKERS.TXT``,
``gender`` and ``name``. The speaker table goes through the generic metadata
join (``format: librispeech_speakers``, registered here in
``METADATA_TABLES``) with ``max_missing = 0``: a speaker absent from the
table is an error listing the clips. To tolerate gaps, set ``speakers_file:
null`` and declare the table under ``metadata_csv`` with ``max_missing``.

``SPEAKERS.TXT`` (OpenSLR SLR12) is ``; ID  |SEX| SUBSET  |MINUTES| NAME``
with comment lines starting with ``;``; the parser gives ``gender`` (``M`` /
``F``) and ``name`` per speaker (the per-speaker subset and minutes are not
clip columns) and raises on an unreadable line or a gender outside ``M``/``F``
rather than skipping it silently.

``fetch`` streams each needed subset tarball from OpenSLR (``r|gz``, never
buffered to disk) and writes only the wanted ``.flac`` members, plus the
transcript files of their chapters and ``SPEAKERS.TXT``; it stops reading a
tarball as soon as everything wanted from it is out.
"""

from __future__ import annotations

import tarfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.core.registry import CORPUS_SOURCES
from autosqa.datagen.corpus.config import CorpusConfig, MetadataCsv
from autosqa.datagen.corpus.manifest import ClipRecord, format_id_list
from autosqa.datagen.corpus.sources.base import CorpusSource, atomic_write_bytes, probe_durations, stream_url
from autosqa.datagen.corpus.speakers import GENDERS, METADATA_TABLES, pipe_rows

__all__ = ["LibriSpeechSource", "OPENSLR_URL", "SUBSETS", "parse_librispeech_speakers"]

OPENSLR_URL = "https://openslr.org/resources/12"
SUBSETS = ("train-clean-100", "train-clean-360", "train-other-500", "dev-clean", "dev-other", "test-clean", "test-other")
_DEFAULT_SPEAKERS_FILE = "SPEAKERS.TXT"


def split_file_id(fid: str) -> tuple[str, str]:
    """``'374-180298-0021' -> ('374', '180298')``."""
    parts = fid.split("-")
    if len(parts) != 3 or not all(parts):
        raise ContractError(f"'{fid}' is not a LibriSpeech file id (<speaker>-<chapter>-<utterance>)")
    return parts[0], parts[1]


@METADATA_TABLES.register("librispeech_speakers")
def parse_librispeech_speakers(path: str | Path, key: str = "speaker") -> dict[str, dict[str, Any]]:
    """``SPEAKERS.TXT`` -> ``{speaker_id: {gender, name}}`` (``key`` is the clip field it joins on)."""
    path = Path(path)
    if not path.is_file():
        raise ContractError(f"LibriSpeech speaker table not found: {path}")
    out: dict[str, dict[str, Any]] = {}
    bad: list[str] = []
    for line_no, parts in pipe_rows(path, ";"):
        if len(parts) < 2:
            bad.append(f"line {line_no}")
            continue
        spk, gender = parts[0], parts[1].upper()
        if gender not in GENDERS:
            bad.append(f"line {line_no} (gender {parts[1]!r})")
            continue
        row: dict[str, Any] = {"gender": gender}
        if len(parts) >= 5:
            row["name"] = " | ".join(parts[4:]).strip()
        if spk in out and out[spk] != row:
            bad.append(f"line {line_no} (speaker {spk} listed twice with different data)")
            continue
        out[spk] = row
    if bad:
        raise ContractError(f"{path}: {len(bad)} unreadable speaker row(s): {format_id_list(bad)}")
    return out


@CORPUS_SOURCES.register("librispeech")
class LibriSpeechSource(CorpusSource):
    name = "librispeech"
    #: Printed in the datasheet (autosqa datagen report).
    licence = "CC BY 4.0 (LibriSpeech, OpenSLR SLR12; Panayotov et al., ICASSP 2015)"
    option_keys = frozenset({"subsets", "speakers_file", "openslr_url"})
    required_options = frozenset({"subsets"})

    def validate_options(self, cfg: CorpusConfig) -> None:
        subsets = cfg.option("subsets")
        if not isinstance(subsets, list) or not subsets or not all(isinstance(s, str) for s in subsets):
            raise cfg.error("subsets must be a non-empty list of OpenSLR subset names", "subsets")
        unknown = sorted(s for s in subsets if s not in SUBSETS)
        if unknown:
            raise cfg.error(f"unknown subset(s) {unknown}; OpenSLR SLR12 has {list(SUBSETS)}", "subsets")
        if "speakers_file" in cfg.options and cfg.options["speakers_file"] is not None:
            if not isinstance(cfg.options["speakers_file"], str):
                raise cfg.error("speakers_file must be a path or null", "speakers_file")
        url = cfg.option("openslr_url", OPENSLR_URL)
        if not isinstance(url, str) or not url:
            raise cfg.error("openslr_url must be a URL", "openslr_url")

    def speakers_path(self, cfg: CorpusConfig) -> Path | None:
        value = cfg.options.get("speakers_file", _DEFAULT_SPEAKERS_FILE)
        if value is None:
            return None
        path = Path(value).expanduser()
        return path if path.is_absolute() else cfg.audio_root / path

    def external_files(self, cfg: CorpusConfig) -> dict[str, Path]:
        path = self.speakers_path(cfg)
        return {"speakers_file": path} if path is not None and path.is_file() else {}

    def metadata_tables(self, cfg: CorpusConfig) -> list[MetadataCsv]:
        spk_path = self.speakers_path(cfg)
        if spk_path is None:
            return []
        if not spk_path.is_file():
            raise cfg.error(
                f"speaker table not found: {spk_path} (set speakers_file: null to scan without gender/name)",
                "speakers_file",
            )
        return [MetadataCsv(path=spk_path, key="speaker", format="librispeech_speakers")]

    # -- scan --------------------------------------------------------------------------------

    def scan(self, cfg: CorpusConfig) -> Iterator[ClipRecord]:
        root = cfg.audio_root
        self.metadata_tables(cfg)  # the table must exist before any audio is probed
        entries: dict[str, tuple[Path, dict]] = {}
        problems: list[str] = []
        for subset in cfg.options["subsets"]:
            subset_dir = root / subset
            if not subset_dir.is_dir():
                raise cfg.error(f"subset directory not found: {subset_dir}", "subsets")
            trans_files = sorted(subset_dir.glob("*/*/*.trans.txt"))
            if not trans_files:
                raise cfg.error(f"no */*/*.trans.txt under {subset_dir}", "subsets")
            for trans in trans_files:
                with open(trans, encoding="utf-8") as fh:
                    for line_no, line in enumerate(fh, 1):
                        line = line.rstrip("\n")
                        if not line.strip():
                            continue
                        parts = line.split(" ", 1)
                        if len(parts) != 2:
                            problems.append(f"{trans}:{line_no} (no transcript text)")
                            continue
                        fid, transcript = parts
                        try:
                            spk, chap = split_file_id(fid)
                        except ContractError as exc:
                            problems.append(f"{trans}:{line_no} ({exc})")
                            continue
                        if trans.parent.name != chap or trans.parent.parent.name != spk:
                            problems.append(f"{trans}:{line_no} ({fid} listed under {trans.parent.relative_to(root)})")
                            continue
                        if fid in entries:
                            problems.append(f"{trans}:{line_no} (duplicate file_id {fid})")
                            continue
                        meta = {"subset": subset, "speaker": spk, "chapter": chap, "transcript": transcript}
                        entries[fid] = (trans.parent / f"{fid}.flac", meta)
        if problems:
            raise ContractError(f"corpus {cfg.code}: {len(problems)} unreadable transcript line(s): {format_id_list(problems)}")

        durations = probe_durations({fid: path for fid, (path, _) in entries.items()})
        for fid, (path, meta) in entries.items():
            yield ClipRecord(file_id=fid, audio_path=path.relative_to(root).as_posix(), duration=durations[fid], meta=meta)
        self.note(f"{len(entries)} clip(s) from {len(cfg.options['subsets'])} subset(s)")

    # -- fetch -----------------------------------------------------------------------------

    def fetch(self, cfg: CorpusConfig, recs: Sequence[ClipRecord]) -> None:
        root = cfg.audio_root
        base_url = cfg.option("openslr_url", OPENSLR_URL).rstrip("/")
        wanted: dict[str, dict[str, Path]] = {}
        bad: list[str] = []
        for rec in recs:
            dst = root / rec.audio_path
            if dst.is_file():
                continue
            subset = rec.meta.get("subset")
            if not isinstance(subset, str) or subset not in SUBSETS:
                bad.append(f"{rec.file_id} (meta.subset={subset!r})")
                continue
            wanted.setdefault(subset, {})[Path(rec.audio_path).name] = dst
        if bad:
            raise ContractError(
                f"corpus {cfg.code}: cannot fetch {len(bad)} clip(s) whose meta.subset is not an OpenSLR subset: "
                f"{format_id_list(bad)}"
            )
        speakers_dst = self.speakers_path(cfg)
        for subset, members in sorted(wanted.items(), key=lambda kv: len(kv[1])):
            url = f"{base_url}/{subset}.tar.gz"
            self._stream_subset(url, subset, members, root, speakers_dst)
            if members:
                raise ContractError(
                    f"corpus {cfg.code}: {len(members)} wanted clip(s) were not in {url}: {format_id_list(sorted(members))}"
                )

    @staticmethod
    def _stream_subset(url: str, subset: str, wanted: dict[str, Path], root: Path, speakers_dst: Path | None) -> None:
        chapters = {name.rsplit("-", 1)[0] for name in wanted}
        need_speakers = speakers_dst is not None and not speakers_dst.is_file()
        with stream_url(url) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                name = Path(member.name).name
                if name == "SPEAKERS.TXT" and need_speakers:
                    data = tf.extractfile(member)
                    if data is not None:
                        atomic_write_bytes(speakers_dst, data.read())  # type: ignore[arg-type]
                    need_speakers = False
                elif name.endswith(".trans.txt") and name[: -len(".trans.txt")] in chapters:
                    spk, chap = name[: -len(".trans.txt")].split("-", 1)
                    dst = root / subset / spk / chap / name
                    data = tf.extractfile(member)
                    if data is not None and not dst.is_file():
                        atomic_write_bytes(dst, data.read())
                elif name.endswith(".flac") and name in wanted:
                    data = tf.extractfile(member)
                    if data is None:
                        continue
                    atomic_write_bytes(wanted.pop(name), data.read())
                    if not wanted and not need_speakers:
                        break
