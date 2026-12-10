"""``noise.catalog``: every clip of every configured source, probed and validated.

Reads ``noise_prep.pool`` (``sources`` plus the keys the sources share).

One record per clip (key ``clip_id``)::

    clip_id, source, file_path, duration, sample_rate, label, category, group_id, label_id, extra

``file_path`` is relative to the ROOT of the source named in ``source``
(``dev_audio/12345.wav``), never absolute: the pool may move (a copy staged
on a node-local disk, ``root: ${NOISE_ROOT}/FSD50K``) without changing a
record, and the path that ends up in the dataset's Noise events
(``src_path``) never carries a machine-specific prefix. :func:`source_roots`
gives ``{source name: root}`` for a run and :func:`resolve_noise_path` the
absolute file of a catalog record or event; ``inject``, ``inject verify``
and the trim statistics all go through them. ``duration`` (seconds, 3
decimals) and ``sample_rate`` come from the file header (:func:`probe`); no
audio is decoded and clips are never cut.
A human-readable ``catalog.csv`` (``extra`` as ``extra_json``) is written next
to ``records.jsonl``.

Validation is strict and names every offender: duplicate clip ids across
sources, empty labels, files that do not exist and files that cannot be
opened all stop the step. A source that filters clips (the AudioSet sources
drop the Speech branch) reports its own counts.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import soundfile as sf

from autosqa.core.errors import ContractError
from autosqa.core.hashing import record_hash
from autosqa.core.io import atomic_open
from autosqa.core.rundir import RunDir
from autosqa.core.step import Step
from autosqa.datagen.noise_prep.config import POOL_SECTION, format_ids, print_summary
from autosqa.datagen.noise_prep.sources import build_sources
from autosqa.datagen.noise_prep.types import NoiseClip

__all__ = ["CATALOG_CSV", "COLUMNS", "NoiseCatalog", "clip_from_record", "probe", "resolve_noise_path", "source_roots"]

CATALOG_CSV = "catalog.csv"
COLUMNS = ("clip_id", "source", "file_path", "duration", "sample_rate", "label", "category", "group_id", "label_id")
PROBE_WORKERS = 16


def probe(path: str | Path) -> tuple[float, int]:
    """``(duration_seconds, sample_rate)`` from the audio header; raises on an unreadable file."""
    info = sf.info(str(path))
    return round(info.frames / float(info.samplerate), 3), int(info.samplerate)


def source_roots(run: RunDir) -> dict[str, Path]:
    """``{source name: resolved root}`` of every source in ``noise_prep.pool`` of ``run.yaml`` (no audio is read)."""
    sources = build_sources(run.config.section(POOL_SECTION), run_dir=run.path, config_dir=run.preset_dir())
    return {src.name: Path(src.root) for src in sources}


def resolve_noise_path(roots: Mapping[str, Path], source: Any, file_path: Any, *, what: str) -> Path:
    """``<root of source>/<file_path>`` for a catalog record or a Noise event; ``what`` names it in errors."""
    if not isinstance(file_path, str) or not file_path or Path(file_path).is_absolute():
        raise ContractError(f"{what}: file_path/src_path must be a non-empty path relative to the source root, got {file_path!r}")
    if source not in roots:
        raise ContractError(f"{what}: noise source {source!r} is not in noise_prep.pool.sources (known: {sorted(roots)})")
    return roots[source] / file_path


def clip_from_record(rec: Mapping[str, Any]) -> NoiseClip:
    """Rebuild a :class:`NoiseClip` from a catalog record (``path`` = the recorded ``file_path``)."""
    return NoiseClip(
        clip_id=rec["clip_id"],
        path=rec["file_path"],
        label=rec["label"],
        category=rec.get("category"),
        group_id=rec.get("group_id"),
        label_id=rec.get("label_id"),
        extra=rec.get("extra") or {},
    )


def _probe_or_error(path: Path) -> tuple[float | None, int | None, str | None]:
    try:
        duration, sample_rate = probe(path)
    except Exception as exc:  # soundfile raises RuntimeError/OSError for unreadable files
        return None, None, f"{type(exc).__name__}: {exc}"
    return duration, sample_rate, None


class NoiseCatalog(Step):
    """Concatenate the configured noise sources into one validated, probed catalog."""

    name = "noise.catalog"
    config_section = POOL_SECTION
    inputs = ()
    key_field = "clip_id"
    batch_size = 0

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._sources: list[Any] | None = None
        self._per_source: Counter[str] = Counter()

    @property
    def sources(self) -> list[Any]:
        if self._sources is None:
            self._sources = build_sources(self.cfg, run_dir=self.rundir.path, config_dir=self.rundir.preset_dir())
        return self._sources

    def external_files(self) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for src in self.sources:
            for label, path in src.external_files().items():
                out[f"{src.name}:{label}"] = Path(path)
        return out

    def iter_inputs(self) -> Iterator[dict]:
        rows: list[dict[str, Any]] = []
        owner: dict[str, str] = {}
        duplicates: list[str] = []
        empty: list[str] = []
        missing: list[str] = []
        absolute: list[str] = []
        self._per_source = Counter()
        for src in self.sources:
            root = Path(src.root)
            if not root.is_dir():
                raise ContractError(
                    f"noise source '{src.name}': root directory not found: {root} "
                    f"(run 'autosqa datagen noise fetch' or put the files there)"
                )
            for clip in src.clips():
                if not isinstance(clip, NoiseClip):
                    raise ContractError(f"noise source '{src.name}' yielded a {type(clip).__name__}, not a NoiseClip")
                self._per_source[src.name] += 1
                if not clip.clip_id:
                    raise ContractError(f"noise source '{src.name}' yielded a clip with an empty clip_id ({clip.path})")
                if clip.clip_id in owner:
                    duplicates.append(f"{clip.clip_id} ({owner[clip.clip_id]}, {src.name})")
                owner[clip.clip_id] = src.name
                if not clip.label or not clip.label.strip():
                    empty.append(clip.clip_id)
                if not clip.path or Path(clip.path).is_absolute():
                    absolute.append(f"{clip.clip_id} ({clip.path})")
                    continue
                file = root / clip.path
                if not file.is_file():
                    missing.append(clip.clip_id)
                rows.append(
                    {
                        "clip_id": clip.clip_id,
                        "source": src.name,
                        "file_path": str(Path(clip.path)),
                        "label": clip.label,
                        "category": clip.category,
                        "group_id": clip.group_id,
                        "label_id": clip.label_id,
                        "extra": dict(clip.extra),
                    }
                )
        problems = []
        if duplicates:
            problems.append(f"{len(duplicates)} duplicate clip_id(s): {format_ids(duplicates)}")
        if empty:
            problems.append(f"{len(empty)} clip(s) with an empty label: {format_ids(empty)}")
        if absolute:
            problems.append(f"{len(absolute)} clip(s) whose path is absolute or empty (a source must yield paths relative to its root): {format_ids(absolute)}")
        if missing:
            problems.append(f"{len(missing)} clip(s) whose audio file does not exist: {format_ids(missing)}")
        if problems:
            raise ContractError(f"step '{self.step_name}': invalid noise pool -- " + "; ".join(problems))
        if not rows:
            raise ContractError(f"step '{self.step_name}': the configured sources yielded no clips")
        for row in rows:
            yield {**row, "_hash": record_hash(row)}

    def process(self, batch: list[dict]) -> list[dict]:
        roots = {src.name: Path(src.root) for src in self.sources}
        paths = [resolve_noise_path(roots, rec["source"], rec["file_path"], what=f"catalog clip {rec['clip_id']}") for rec in batch]
        with ThreadPoolExecutor(max_workers=PROBE_WORKERS) as pool:
            probed = list(pool.map(_probe_or_error, paths))
        outputs: list[dict] = []
        failures: list[str] = []
        for rec, (duration, sample_rate, error) in zip(batch, probed, strict=True):
            if error is not None:
                failures.append(f"{rec['clip_id']}: {error}")
                continue
            outputs.append(
                {
                    "clip_id": rec["clip_id"],
                    "source": rec["source"],
                    "file_path": rec["file_path"],
                    "duration": duration,
                    "sample_rate": sample_rate,
                    "label": rec["label"],
                    "category": rec["category"],
                    "group_id": rec["group_id"],
                    "label_id": rec["label_id"],
                    "extra": rec["extra"],
                }
            )
        if failures:
            raise ContractError(
                f"step '{self.step_name}': {len(failures)} clip(s) cannot be opened as audio: {format_ids(failures)}"
            )
        return outputs

    def outputs(self) -> dict[str, Path]:
        return {"catalog_csv": self.step_dir / CATALOG_CSV}

    def finalize(self, records: list[dict]) -> None:
        write_catalog_csv(self.step_dir / CATALOG_CSV, records)
        rates = Counter(r["sample_rate"] for r in records)
        hours = sum(r["duration"] for r in records) / 3600.0
        per_source = self._per_source or Counter(r["source"] for r in records)
        lines = [
            f"sources: {len(self.sources)} -> " + ", ".join(f"{k} {v}" for k, v in per_source.items()),
            f"records in: {len(records)}  out: {len(records)}  skipped: 0 (a clip that cannot be read is an error)",
            f"stale progress rows ignored: {self.n_stale_ignored}",
            f"distinct labels: {len({r['label'] for r in records})}  total audio: {hours:.1f} h  "
            f"sample rates: {dict(sorted(rates.items()))}",
        ]
        for src in self.sources:
            lines.extend(f"{src.name}: {note}" for note in getattr(src, "notes", ()))
        lines.append(f"wrote {self.step_dir / CATALOG_CSV}")
        print_summary(self.step_name, lines)


def write_catalog_csv(path: Path, records: list[dict]) -> None:
    with atomic_open(path, "w", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([*COLUMNS, "extra_json"])
        for rec in records:
            writer.writerow([*("" if rec[c] is None else rec[c] for c in COLUMNS), json.dumps(rec["extra"], ensure_ascii=False, sort_keys=True)])
