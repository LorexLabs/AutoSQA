"""``mls_hf``: Multilingual LibriSpeech in the official layout, fetched from the Hugging Face mirror.

Layout under ``audio_root`` (the official ``mls_<language>`` tree)::

    <subset>/audio/<speaker>/<book>/<speaker>_<book>_<utt>.flac
    <subset>/transcripts.txt          # optional: "<file_id>\\t<text>" lines
    metainfo.txt                      # SPEAKER | GENDER | PARTITION | MINUTES | BOOK ID | TITLE | CHAPTER

Corpus YAML options::

    mls_language: german              # required; the dataset directory name mls_<language> on the mirror
    subsets: [train]                  # required; any of train, dev, test
    metainfo: metainfo.txt            # optional; relative to audio_root; null = no gender column
    hf_url: https://huggingface.co/datasets/facebook/multilingual_librispeech/resolve/main/data   # optional
    workers: 4                        # optional; parallel tarball downloads in fetch

``meta`` carries ``subset``, ``speaker``, ``book``, ``gender`` (from
``metainfo.txt`` through the generic metadata join, ``format:
mls_metainfo``, registered here in ``METADATA_TABLES``; a speaker without an
entry is an error listing the clips -- set ``metainfo: null`` and declare the
table under ``metadata_csv`` with ``max_missing`` to tolerate gaps) and
``transcript`` when ``<subset>/transcripts.txt`` exists.

``metainfo.txt`` is ``SPEAKER | GENDER | PARTITION | MINUTES | BOOK ID |
TITLE | CHAPTER``, one line per (speaker, book), header line starting with
``SPEAKER``; the parser gives ``gender`` per speaker and raises on an
unreadable line, a gender outside ``M``/``F`` or a speaker listed with two
genders.

``fetch`` downloads the per-(speaker, book) tarballs
``mls_<language>/<subset>/audio/<speaker>_<book>_<part>.tar.gz`` of the
missing clips, walking ``part`` upward until the mirror answers 404, and
extracts only the wanted members verbatim (they are already 16 kHz FLAC).
``metainfo.txt`` is downloaded when absent. A non-404 network error is an
error, not the end of a book.
"""

from __future__ import annotations

import io
import tarfile
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.core.registry import CORPUS_SOURCES
from autosqa.datagen.corpus.config import CorpusConfig, MetadataCsv
from autosqa.datagen.corpus.manifest import ClipRecord, format_id_list
from autosqa.datagen.corpus.sources.base import CorpusSource, atomic_write_bytes, fetch_url, probe_durations
from autosqa.datagen.corpus.speakers import GENDERS, METADATA_TABLES, pipe_rows

__all__ = ["HF_URL", "MlsHfSource", "SUBSETS", "parse_mls_metainfo"]

HF_URL = "https://huggingface.co/datasets/facebook/multilingual_librispeech/resolve/main/data"
SUBSETS = ("train", "dev", "test")
_DEFAULT_METAINFO = "metainfo.txt"
_MAX_PARTS = 1000


def split_file_id(fid: str) -> tuple[str, str]:
    """``'4800_10003_0014901' -> ('4800', '10003')``."""
    parts = fid.split("_")
    if len(parts) != 3 or not all(parts):
        raise ContractError(f"'{fid}' is not an MLS file id (<speaker>_<book>_<utterance>)")
    return parts[0], parts[1]


@METADATA_TABLES.register("mls_metainfo")
def parse_mls_metainfo(path: str | Path, key: str = "speaker") -> dict[str, dict[str, Any]]:
    """MLS ``metainfo.txt`` -> ``{speaker_id: {gender}}`` (one entry per speaker; ``key`` is the clip field)."""
    path = Path(path)
    if not path.is_file():
        raise ContractError(f"MLS metainfo table not found: {path}")
    out: dict[str, dict[str, Any]] = {}
    bad: list[str] = []
    for line_no, parts in pipe_rows(path, None):
        if len(parts) < 2:
            bad.append(f"line {line_no}")
            continue
        spk, gender = parts[0], parts[1].upper()
        if spk.upper().startswith("SPEAKER"):
            continue  # header
        if gender not in GENDERS:
            bad.append(f"line {line_no} (gender {parts[1]!r})")
            continue
        prior = out.get(spk)
        if prior is not None and prior["gender"] != gender:
            bad.append(f"line {line_no} (speaker {spk} is {prior['gender']} elsewhere, {gender} here)")
            continue
        out[spk] = {"gender": gender}
    if bad:
        raise ContractError(f"{path}: {len(bad)} unreadable metainfo row(s): {format_id_list(bad)}")
    return out


def read_transcripts(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    bad: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2 or not parts[0]:
                bad.append(f"line {line_no}")
                continue
            out[parts[0]] = parts[1]
    if bad:
        raise ContractError(f"{path}: {len(bad)} unreadable transcript line(s): {format_id_list(bad)}")
    return out


@CORPUS_SOURCES.register("mls_hf")
class MlsHfSource(CorpusSource):
    name = "mls_hf"
    #: Printed in the datasheet (autosqa datagen report).
    licence = "CC BY 4.0 (Multilingual LibriSpeech, OpenSLR SLR94; Pratap et al., Interspeech 2020)"
    option_keys = frozenset({"mls_language", "subsets", "metainfo", "hf_url", "workers"})
    required_options = frozenset({"mls_language", "subsets"})

    def validate_options(self, cfg: CorpusConfig) -> None:
        lang = cfg.option("mls_language")
        if not isinstance(lang, str) or not lang.strip() or "/" in lang:
            raise cfg.error("mls_language must be the MLS language directory name, e.g. german", "mls_language")
        subsets = cfg.option("subsets")
        if not isinstance(subsets, list) or not subsets or not all(isinstance(s, str) for s in subsets):
            raise cfg.error("subsets must be a non-empty list drawn from train, dev, test", "subsets")
        unknown = sorted(s for s in subsets if s not in SUBSETS)
        if unknown:
            raise cfg.error(f"unknown subset(s) {unknown}; MLS has {list(SUBSETS)}", "subsets")
        if "metainfo" in cfg.options and cfg.options["metainfo"] is not None and not isinstance(cfg.options["metainfo"], str):
            raise cfg.error("metainfo must be a path or null", "metainfo")
        url = cfg.option("hf_url", HF_URL)
        if not isinstance(url, str) or not url:
            raise cfg.error("hf_url must be a URL", "hf_url")
        workers = cfg.option("workers", 4)
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise cfg.error(f"workers must be a positive integer, got {workers!r}", "workers")

    def metainfo_path(self, cfg: CorpusConfig) -> Path | None:
        value = cfg.options.get("metainfo", _DEFAULT_METAINFO)
        if value is None:
            return None
        path = Path(value).expanduser()
        return path if path.is_absolute() else cfg.audio_root / path

    def external_files(self, cfg: CorpusConfig) -> dict[str, Path]:
        files: dict[str, Path] = {}
        meta = self.metainfo_path(cfg)
        if meta is not None and meta.is_file():
            files["metainfo"] = meta
        for subset in cfg.options["subsets"]:
            tr = cfg.audio_root / subset / "transcripts.txt"
            if tr.is_file():
                files[f"transcripts:{subset}"] = tr
        return files

    def metadata_tables(self, cfg: CorpusConfig) -> list[MetadataCsv]:
        meta_path = self.metainfo_path(cfg)
        if meta_path is None:
            return []
        if not meta_path.is_file():
            raise cfg.error(f"metainfo table not found: {meta_path} (set metainfo: null to scan without gender)", "metainfo")
        return [MetadataCsv(path=meta_path, key="speaker", format="mls_metainfo")]

    # -- scan --------------------------------------------------------------------------------

    def scan(self, cfg: CorpusConfig) -> Iterator[ClipRecord]:
        root = cfg.audio_root
        self.metadata_tables(cfg)  # the table must exist before any audio is probed
        entries: dict[str, tuple[Path, dict]] = {}
        problems: list[str] = []
        n_with_transcript = 0
        for subset in cfg.options["subsets"]:
            audio_dir = root / subset / "audio"
            if not audio_dir.is_dir():
                raise cfg.error(f"subset audio directory not found: {audio_dir}", "subsets")
            transcripts_file = root / subset / "transcripts.txt"
            transcripts = read_transcripts(transcripts_file) if transcripts_file.is_file() else None
            files = sorted(audio_dir.glob("*/*/*.flac"))
            if not files:
                raise cfg.error(f"no */*/*.flac under {audio_dir}", "subsets")
            for path in files:
                fid = path.stem
                try:
                    spk, book = split_file_id(fid)
                except ContractError as exc:
                    problems.append(f"{path.relative_to(root)} ({exc})")
                    continue
                if path.parent.name != book or path.parent.parent.name != spk:
                    problems.append(f"{path.relative_to(root)} (directory does not match the file id)")
                    continue
                if fid in entries:
                    problems.append(f"{path.relative_to(root)} (duplicate file_id {fid})")
                    continue
                meta: dict = {"subset": subset, "speaker": spk, "book": book}
                if transcripts is not None and fid in transcripts:
                    meta["transcript"] = transcripts[fid]
                    n_with_transcript += 1
                entries[fid] = (path, meta)
        if problems:
            raise ContractError(f"corpus {cfg.code}: {len(problems)} file(s) do not fit the MLS layout: {format_id_list(problems)}")

        durations = probe_durations({fid: path for fid, (path, _) in entries.items()})
        for fid, (path, meta) in entries.items():
            yield ClipRecord(file_id=fid, audio_path=path.relative_to(root).as_posix(), duration=durations[fid], meta=meta)
        self.note(f"{len(entries)} clip(s) from {len(cfg.options['subsets'])} subset(s); {n_with_transcript} with a transcript")

    # -- fetch -----------------------------------------------------------------------------

    def fetch(self, cfg: CorpusConfig, recs: Sequence[ClipRecord]) -> None:
        root = cfg.audio_root
        base_url = cfg.option("hf_url", HF_URL).rstrip("/")
        lang = cfg.options["mls_language"]
        books: dict[tuple[str, str, str], dict[str, Path]] = {}
        bad: list[str] = []
        for rec in recs:
            dst = root / rec.audio_path
            if dst.is_file():
                continue
            subset, spk, book = rec.meta.get("subset"), rec.meta.get("speaker"), rec.meta.get("book")
            if subset not in SUBSETS or not isinstance(spk, str) or not isinstance(book, str):
                bad.append(f"{rec.file_id} (subset={subset!r}, speaker={spk!r}, book={book!r})")
                continue
            books.setdefault((subset, spk, book), {})[rec.file_id] = dst
        if bad:
            raise ContractError(
                f"corpus {cfg.code}: cannot fetch {len(bad)} clip(s) without meta.subset/speaker/book: {format_id_list(bad)}"
            )
        meta_path = self.metainfo_path(cfg)
        if meta_path is not None and not meta_path.is_file():
            data = fetch_url(f"{base_url}/mls_{lang}/metainfo.txt")
            if data is None:
                raise ContractError(f"corpus {cfg.code}: {base_url}/mls_{lang}/metainfo.txt not found on the mirror")
            atomic_write_bytes(meta_path, data)
        if not books:
            return

        def do_book(key: tuple[str, str, str]) -> tuple[tuple[str, str, str], list[str]]:
            subset, spk, book = key
            wanted = books[key]
            part = 0
            while wanted and part < _MAX_PARTS:
                url = f"{base_url}/mls_{lang}/{subset}/audio/{spk}_{book}_{part:03d}.tar.gz"
                part += 1
                data = fetch_url(url)
                if data is None:
                    break  # 404: no more parts for this book
                with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                    for member in tf.getmembers():
                        name = Path(member.name).name
                        if not name.endswith(".flac"):
                            continue
                        fid = name[: -len(".flac")]
                        dst = wanted.get(fid)
                        if dst is None:
                            continue
                        payload = tf.extractfile(member)
                        if payload is None:
                            continue
                        atomic_write_bytes(dst, payload.read())
                        wanted.pop(fid)
            return key, sorted(wanted)

        workers = int(cfg.option("workers", 4))
        leftovers: list[str] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for key, left in pool.map(do_book, sorted(books)):
                leftovers.extend(f"{fid} ({key[0]}/{key[1]}/{key[2]})" for fid in left)
        if leftovers:
            raise ContractError(
                f"corpus {cfg.code}: {len(leftovers)} wanted clip(s) were not found in their book tarballs: "
                f"{format_id_list(leftovers)}"
            )
