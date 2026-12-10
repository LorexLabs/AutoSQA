"""``noise.plan``: which noise clip each speech clip receives.

Inputs: the catalog and the split (upstream steps) and the final speech
manifest ``manifests/<CODE>.json`` of every corpus of the run -- the keys of
``corpora:`` in ``run.yaml``, located through the corpus layer's
:func:`~autosqa.datagen.corpus.scan.final_manifest_path` (external files, so
an edited manifest makes the plan stale; the schema is that of
:mod:`autosqa.datagen.corpus.manifest`). ``sampling.corpus_codes`` must list
exactly those codes: the plan is frozen to one corpus set. Which speech clips
receive noise, and in which split they are, is decided exactly as the
injection step will decide it: ``decide_cells(file_id, run.seed, cells)`` and
``speech_split_for(code, file_id, speech_split.ratios, speech_split.seed)``;
the top-level ``cells`` and ``speech_split`` sections are therefore part of
this step's fingerprint (``config_section = ("noise_prep.plan", "cells",
"speech_split")``); ``speech_split`` is read through the same function as
``inject`` reads it.

Configuration (the step's own section ``noise_prep.plan``)::

    noise_prep:
      plan:
        label_space: {use: flat, table: null}        # pools are keyed by canon(label)
        sampling:
          use: balanced_sqrt                         # NOISE_SAMPLERS strategy; extra keys go to plan()
          sqrt_exponent: 0.5
          reuse_cap: 15
          seed: 42
          exclude: null                              # CSV with a clip_id column, or null
          corpus_codes: [LS, MLSEN]              # must equal the corpora of run.yaml
    speech_split: {ratios: [0.9, 0.05, 0.05], seed: 42}  # top level: read by noise.plan and inject alike

One record per noisy speech clip (key ``sample_id`` = ``<CODE>:<file_id>``)::

    sample_id, speech_split, noise_clip_id, label, category, label_id

``label`` is the label space's canonical label of the noise clip, ``category``
the space's category for it (or the clip's own when the space has none) and
``label_id`` the clip's label id. ``plan.csv`` is written next to
``records.jsonl``. This is a whole-set step: the sampler sees all speech clips
at once and the plan is recomputed as a whole whenever anything changed.
Records are ordered train, val, test and by ``(code, file_id)`` inside a split.
"""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, ContractError
from autosqa.core.hashing import record_hash
from autosqa.core.ids import SPLITS, decide_cells, speech_split_for, validate_corpus_code
from autosqa.core.io import atomic_open
from autosqa.core.step import Step
from autosqa.datagen.noise_prep.catalog import clip_from_record
from autosqa.datagen.noise_prep.config import (
    PLAN_SECTION,
    format_ids,
    print_summary,
    require_key,
    resolve_path,
)
from autosqa.datagen.noise_prep.label_spaces import build_label_space, label_space_files
from autosqa.datagen.noise_prep.registry import NOISE_SAMPLERS
from autosqa.datagen.noise_prep.types import NoiseClip, SpeechClip

__all__ = ["PLAN_COLUMNS", "PLAN_CSV", "NoisePlan", "read_manifest_file_ids", "sampling_config"]

PLAN_CSV = "plan.csv"
PLAN_COLUMNS = ("sample_id", "speech_split", "noise_clip_id", "label", "category", "label_id")
RESERVED_SAMPLING_KEYS = ("use", "seed", "exclude", "corpus_codes")


def sampling_config(section: dict[str, Any]) -> dict[str, Any]:
    """Validated ``noise_prep.plan.sampling``: use, seed, exclude, corpus_codes and the sampler's own params."""
    cfg = require_key(section, "sampling", where=PLAN_SECTION, type_=dict)
    where = f"{PLAN_SECTION}.sampling"
    use = require_key(cfg, "use", where=where, type_=str)
    seed = require_key(cfg, "seed", where=where, type_=int)
    exclude = require_key(cfg, "exclude", where=where, type_=str, nullable=True)
    codes = require_key(cfg, "corpus_codes", where=where, type_=list)
    if not codes or not all(isinstance(c, str) for c in codes):
        raise ConfigError("expected a non-empty list of corpus codes", path=f"{where}.corpus_codes")
    for code in codes:
        try:
            validate_corpus_code(code)
        except ContractError as exc:
            raise ConfigError(str(exc), path=f"{where}.corpus_codes") from exc
    if len(set(codes)) != len(codes):
        raise ConfigError(f"corpus codes are not unique: {codes}", path=f"{where}.corpus_codes")
    params = {k: v for k, v in cfg.items() if k not in RESERVED_SAMPLING_KEYS}
    return {"use": use, "seed": seed, "exclude": exclude, "corpus_codes": list(codes), "params": params}


def read_manifest_file_ids(path: Path, code: str) -> list[str]:
    """The ``file_id`` of every clip of the speech manifest ``manifests/<CODE>.json``.

    The manifest schema (and its ``.sha256`` sidecar check) belongs to
    :mod:`autosqa.datagen.corpus.manifest`; the plan only needs the ids.
    """
    from autosqa.datagen.corpus.manifest import read_manifest

    manifest = read_manifest(path)
    if manifest.code != code:
        raise ContractError(f"manifest {path} declares corpus code {manifest.code!r}, expected {code!r} from its file name")
    return [clip.file_id for clip in manifest.clips]


class NoisePlan(Step):
    """Whole-set step producing the sampling plan; see the module docstring."""

    name = "noise.plan"
    config_section = (PLAN_SECTION, "cells", "speech_split")
    inputs = ("noise.split", "noise.catalog")
    key_field = "sample_id"
    batch_size = 0

    # -- configuration ------------------------------------------------------------

    def _base_dir(self) -> Path:
        return self.rundir.preset_dir()

    def _cells(self) -> dict[str, float]:
        cfg = self.rundir.config
        cells = {k: cfg.require(f"cells.{k}", (int, float)) for k in ("clean", "noise_only", "distortion_only")}
        if sum(cells.values()) > 1 + 1e-9:
            raise ConfigError(f"cells.clean + noise_only + distortion_only must be at most 1, got {cells}", path="cells")
        return cells

    def _label_space_cfg(self) -> dict[str, Any]:
        return require_key(self.cfg, "label_space", where=PLAN_SECTION, type_=dict)

    def _manifest_paths(self) -> dict[str, Path]:
        """``{code: manifests/<CODE>.json}`` for ``sampling.corpus_codes``, which must be the corpora of run.yaml."""
        from autosqa.datagen.corpus.config import run_corpus_codes
        from autosqa.datagen.corpus.scan import final_manifest_path

        codes = sampling_config(self.cfg)["corpus_codes"]
        declared = run_corpus_codes(self.rundir)
        missing = sorted(set(declared) - set(codes))
        unknown = sorted(set(codes) - set(declared))
        if missing or unknown:
            raise ConfigError(
                f"sampling.corpus_codes {codes} must list exactly the corpora of run.yaml ({declared}); "
                f"not listed: {missing or 'none'}, not a corpus of the run: {unknown or 'none'}. "
                "The plan is frozen to one corpus set: list every corpus of the run.",
                path=f"{PLAN_SECTION}.sampling.corpus_codes",
                source=self.rundir.config.source,
            )
        paths = {code: final_manifest_path(self.rundir, code) for code in codes}
        absent = [code for code, path in paths.items() if not path.is_file()]
        if absent:
            raise ContractError(
                f"step '{self.step_name}': no final manifest for corpus {absent} ({paths[absent[0]]}); run "
                "'autosqa datagen corpus scan' (and 'datagen filter select' for a corpus with a filtering block) "
                "first, or write manifests/<CODE>.json by hand"
            )
        return paths

    def _exclude_path(self) -> Path | None:
        exclude = sampling_config(self.cfg)["exclude"]
        if exclude is None:
            return None
        return resolve_path(exclude, self._base_dir(), path=f"{PLAN_SECTION}.sampling.exclude")

    def external_files(self) -> dict[str, Path]:
        out = {f"manifest:{code}": path for code, path in self._manifest_paths().items()}
        out.update(label_space_files(self._label_space_cfg(), base_dir=self._base_dir()))
        exclude = self._exclude_path()
        if exclude is not None:
            out["exclude"] = exclude
        return out

    # -- inputs: the speech clips that receive noise -------------------------------

    def iter_inputs(self) -> Iterator[dict]:
        from autosqa.datagen.distortion.engine import speech_split_config  # the one reader inject uses too

        cells = self._cells()
        ratios, split_seed = speech_split_config(self.rundir.config)
        seed = self.rundir.config.seed
        by_split: dict[str, list[tuple[str, str]]] = {s: [] for s in SPLITS}
        self._n_speech = 0
        for code, path in self._manifest_paths().items():
            file_ids = read_manifest_file_ids(path, code)
            self._n_speech += len(file_ids)
            for fid in file_ids:
                if decide_cells(fid, seed, cells)[0]:
                    by_split[speech_split_for(code, fid, ratios, split_seed)].append((code, fid))
        for s in SPLITS:
            for code, fid in sorted(by_split[s]):
                row = {"sample_id": f"{code}:{fid}", "corpus": code, "file_id": fid, "speech_split": s}
                yield {**row, "_hash": record_hash(row)}

    # -- pools: catalog x split, through the label space ---------------------------

    def _excluded(self, catalog: dict[str, dict]) -> set[str]:
        path = self._exclude_path()
        if path is None:
            return set()
        if not path.is_file():
            raise ConfigError(f"exclusion list not found: {path}", path=f"{PLAN_SECTION}.sampling.exclude")
        ids: list[str] = []
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or "clip_id" not in reader.fieldnames:
                raise ContractError(f"exclusion list {path} has no 'clip_id' column")
            for row_no, r in enumerate(reader, 2):
                cid = (r.get("clip_id") or "").strip()
                if not cid:
                    raise ConfigError(
                        f"exclusion list {path}: row {row_no} has an empty clip_id (remove the row or fill it in)",
                        path=f"{PLAN_SECTION}.sampling.exclude",
                    )
                ids.append(cid)
        unknown = [i for i in ids if i not in catalog]
        if unknown:
            raise ContractError(
                f"exclusion list {path} names {len(unknown)} clip_id(s) that are not in the catalog: {format_ids(unknown)}"
            )
        return set(ids)

    def _pools(self) -> dict[str, Any]:
        catalog = {rec["clip_id"]: rec for rec in self.rundir.iter_records("noise.catalog")}
        split = {rec["clip_id"]: rec["split"] for rec in self.rundir.iter_records("noise.split")}
        no_split = [cid for cid in catalog if cid not in split]
        no_catalog = [cid for cid in split if cid not in catalog]
        if no_split or no_catalog:
            raise ContractError(
                f"catalog and split disagree: {len(no_split)} catalog clip(s) without a split "
                f"({format_ids(no_split)}); {len(no_catalog)} split row(s) without a catalog clip ({format_ids(no_catalog)})"
            )
        excluded = self._excluded(catalog)
        space_cfg = self._label_space_cfg()
        space = build_label_space(
            space_cfg, base_dir=self._base_dir(), catalog_labels=[rec["label"] for rec in catalog.values()]
        )
        pools: dict[str, dict[str, list[NoiseClip]]] = {s: defaultdict(list) for s in SPLITS}
        canon_of: dict[str, str] = {}
        unknown: dict[str, list[str]] = defaultdict(list)
        for cid, rec in catalog.items():
            if cid in excluded:
                continue
            canon = space.canon(rec["label"])
            if canon is None:
                unknown[rec["label"]].append(cid)
                continue
            canon_of[cid] = canon
            pools[split[cid]][canon].append(clip_from_record(rec))
        if unknown:
            n = sum(len(v) for v in unknown.values())
            detail = "; ".join(f"{label!r} ({len(ids)}: {format_ids(ids, 3)})" for label, ids in sorted(unknown.items())[:20])
            more = f" (+{len(unknown) - 20} more labels)" if len(unknown) > 20 else ""
            raise ContractError(
                f"{n} catalog clip(s) carry {len(unknown)} label(s) unknown to label space "
                f"'{space_cfg.get('use')}': {detail}{more}. Add them to the label table or exclude the clips."
            )
        return {
            "catalog": catalog,
            "split": split,
            "excluded": excluded,
            "space": space,
            "canon_of": canon_of,
            "pools": {s: dict(v) for s, v in pools.items()},
        }

    # -- the plan -------------------------------------------------------------------

    def process(self, batch: list[dict]) -> list[dict]:
        sampling = sampling_config(self.cfg)
        state = self._pools()
        catalog, split, excluded = state["catalog"], state["split"], state["excluded"]
        space, canon_of, pools = state["space"], state["canon_of"], state["pools"]
        demand: dict[str, list[SpeechClip]] = {s: [] for s in SPLITS}
        for rec in batch:
            demand[rec["speech_split"]].append(SpeechClip(rec["corpus"], rec["file_id"]))
        starved = [s for s in SPLITS if demand[s] and not pools[s]]
        if starved:
            detail = "; ".join(f"split '{s}': {len(demand[s])} speech clips but 0 noise clips" for s in starved)
            raise ContractError(
                f"step '{self.step_name}': {detail} (after exclusion). Change noise_prep.split.ratios, "
                "add noise clips or exclude fewer"
            )
        sampler = NOISE_SAMPLERS.get(sampling["use"])()
        rng = random.Random(sampling["seed"])
        try:
            rows = list(sampler.plan(pools, demand, rng=rng, **sampling["params"]))
        except TypeError as exc:
            raise ConfigError(
                f"sampler '{sampling['use']}' does not accept these parameters: {exc}", path=f"{PLAN_SECTION}.sampling"
            ) from exc

        by_sample: dict[str, Any] = {}
        for row in rows:
            if row.sample_id in by_sample:
                raise ContractError(f"sampler '{sampling['use']}' returned two rows for sample '{row.sample_id}'")
            by_sample[row.sample_id] = row
        expected = [rec["sample_id"] for rec in batch]
        missing = [sid for sid in expected if sid not in by_sample]
        extra = sorted(set(by_sample) - set(expected))
        if missing or extra:
            raise ContractError(
                f"sampler '{sampling['use']}' must return exactly one row per speech clip: "
                f"{len(missing)} missing ({format_ids(missing)}), {len(extra)} unexpected ({format_ids(extra)})"
            )

        outputs: list[dict] = []
        used_by_split: dict[str, set[str]] = defaultdict(set)
        leaks: list[str] = []
        for rec in batch:
            row = by_sample[rec["sample_id"]]
            cid = row.noise_clip_id
            if cid not in catalog:
                raise ContractError(f"sampler returned unknown noise clip '{cid}' for sample '{rec['sample_id']}'")
            if cid in excluded:
                raise ContractError(f"sampler assigned excluded noise clip '{cid}' to sample '{rec['sample_id']}'")
            if row.speech_split != rec["speech_split"] or split[cid] != rec["speech_split"]:
                leaks.append(f"{rec['sample_id']} ({rec['speech_split']}) <- {cid} ({split[cid]})")
            used_by_split[rec["speech_split"]].add(cid)
            canon = canon_of[cid]
            outputs.append(
                {
                    "sample_id": rec["sample_id"],
                    "speech_split": rec["speech_split"],
                    "noise_clip_id": cid,
                    "label": canon,
                    "category": space.category(canon) or catalog[cid].get("category"),
                    "label_id": catalog[cid].get("label_id"),
                }
            )
        if leaks:
            raise ContractError(f"{len(leaks)} assignment(s) cross speech/noise splits: {format_ids(leaks)}")
        for x, y in combinations(SPLITS, 2):
            shared = used_by_split[x] & used_by_split[y]
            if shared:
                raise ContractError(f"{len(shared)} noise clip(s) used by both {x} and {y} speech: {format_ids(sorted(shared))}")

        self._stats = {
            "excluded": len(excluded),
            "pool_sizes": {s: sum(len(v) for v in pools[s].values()) for s in SPLITS},
            "pool_labels": {s: len(pools[s]) for s in SPLITS},
            "uses": Counter(o["noise_clip_id"] for o in outputs),
            "cap": sampling["params"].get("reuse_cap"),
        }
        return outputs

    def outputs(self) -> dict[str, Path]:
        return {"plan_csv": self.step_dir / PLAN_CSV}

    def finalize(self, records: list[dict]) -> None:
        write_plan_csv(self.step_dir / PLAN_CSV, records)
        st = getattr(self, "_stats", None) or {}
        counts = Counter(r["speech_split"] for r in records)
        lines = [
            f"speech clips: {getattr(self, '_n_speech', '?')} -> noisy samples: {len(records)} "
            f"({', '.join(f'{s} {counts[s]}' for s in SPLITS)})",
            f"records in: {len(records)}  out: {len(records)}  skipped: 0 (every noisy speech clip must get a noise clip)",
            f"stale progress rows ignored: {self.n_stale_ignored}",
        ]
        if st:
            lines.append(
                "noise pool after exclusion: "
                + ", ".join(f"{s} {st['pool_sizes'][s]} clips / {st['pool_labels'][s]} labels" for s in SPLITS)
                + f"  (excluded {st['excluded']})"
            )
            uses = st["uses"]
            cap = st["cap"]
            if uses:
                hist = Counter(uses.values())
                lines.append(
                    f"reuse: cap={cap}  max={max(uses.values())}  clips used={len(uses)}  "
                    f"histogram {dict(sorted(hist.items()))}"
                )
        for s in SPLITS:
            sub = [r for r in records if r["speech_split"] == s]
            if not sub:
                continue
            v = sorted(Counter(r["label"] for r in sub).values())
            lines.append(f"{s}: {len(sub)} samples over {len(v)} labels; samples/label min={v[0]} p50={v[len(v) // 2]} max={v[-1]}")
        lines.append(f"wrote {self.step_dir / PLAN_CSV}")
        print_summary(self.step_name, lines)

    # -- dry run ----------------------------------------------------------------------

    def dry_run(self) -> None:
        """Print the pools, the demand and the sampler's predicted distribution; write nothing."""
        self.collect_inputs()
        sampling = sampling_config(self.cfg)
        inputs = list(self.iter_inputs())
        state = self._pools()
        pools = state["pools"]
        demand = Counter(rec["speech_split"] for rec in inputs)
        print(f"[pool] excluded {len(state['excluded'])} clip(s)")
        for s in SPLITS:
            n = sum(len(v) for v in pools[s].values())
            print(f"[pool] {s:5} {n:6} noise clips in {len(pools[s]):3} labels")
        print(f"[speech] {self._n_speech} clips -> {len(inputs)} noisy samples ({100.0 * len(inputs) / max(self._n_speech, 1):.1f}%)")
        for s in SPLITS:
            print(f"   {s:5} {demand[s]:7}")
        sampler = NOISE_SAMPLERS.get(sampling["use"])()
        predict = getattr(sampler, "predict", None)
        if predict is None:
            print(f"[dry-run] sampler '{sampling['use']}' offers no prediction (no predict() method)")
        else:
            tot: dict[str, float] = defaultdict(float)
            for s in SPLITS:
                sizes = {label: len(clips) for label, clips in pools[s].items()}
                for label, v in predict(sizes, demand[s], **sampling["params"]).items():
                    tot[label] += v
            grand = sum(tot.values())
            print(f"\n[dry-run] predicted distribution over {len(tot)} labels ({grand:.0f} events)")
            print(f"  {'label':<40}{'events':>9}{'share':>9}")
            for label in sorted(tot, key=lambda k: -tot[k]):
                print(f"  {label[:40]:<40}{tot[label]:>9.0f}{100.0 * tot[label] / max(grand, 1e-9):>8.2f}%")
            sh = sorted(v / grand for v in tot.values() if v > 0) if grand else []
            if sh:
                print(
                    f"\n  min {sh[0] * 100:.2f}%  median {sh[len(sh) // 2] * 100:.2f}%  "
                    f"max {sh[-1] * 100:.2f}%  max/min {sh[-1] / sh[0]:.1f}x"
                )
        print("[dry-run] nothing written")


def write_plan_csv(path: Path, records: Sequence[dict]) -> None:
    with atomic_open(path, "w", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(PLAN_COLUMNS)
        for rec in records:
            writer.writerow(["" if rec[c] is None else rec[c] for c in PLAN_COLUMNS])
