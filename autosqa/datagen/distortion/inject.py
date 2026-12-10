"""``inject``: mix the planned noise into the clean clips, apply distortions, write the degraded audio.

Inputs: the speech manifests ``manifests/<CODE>.json`` of every corpus of the
run (external files) and -- when the cells give noise a non-zero share -- the
upstream steps ``noise.plan`` (which noise clip a speech clip gets) and
``noise.catalog`` (where that clip is). One step covers all corpora; records
carry ``corpus``.

One record per manifest clip, clean clips included (key ``file_id``)::

    file_id, clip_id, corpus, language, split, cell, audio_path, duration, meta{},
    degraded_path, audio_hash, events[], dropped[]

``audio_path`` is the clean source exactly as in the manifest; ``degraded_path``
is ``steps/inject/audio/<CODE>/<clip_id>.flac`` relative to the run directory
and is written for **every** clip (a clean clip is decoded and written through
the same writer, so the audio directory is self-contained); ``audio_hash`` is
the hash of the 16-bit PCM that was written (``autosqa run verify --audio``
re-checks it). ``events`` is the final event schema::

    {type: "Noise", start, end, snr, label, category, label_id, source, noise_clip_id, src_path, src_start, src_dur}
    {type: "Distortion", start, end, label, params{...}}

``start`` / ``end`` are seconds in the degraded clip (3 decimals), ``snr`` dB (2
decimals); ``src_path`` is the catalog's ``file_path`` (relative to the root of the source named in ``source``, never absolute) and ``src_start`` /
``src_dur`` locate the mixed slice inside that file. ``cell`` names what the
clip actually contains (``clean`` | ``noise_only`` | ``distortion_only`` |
``noise_and_distortion``). ``dropped`` is normally empty; it lists noise that was
planned by the cell draw but not applied: ``noise:unplaceable`` (the placement
rejected every attempt; gated by ``noise.max_unplaceable``, a fraction of the
clips that were to receive noise, default 0). A clip whose cell draw gives it
noise but that has no row in the frozen plan is an error of the step (the ids
are listed): the plan is authoritative and must be complete.

Fail-loud rules: a manifest clip or a planned noise clip whose file does not
exist, a plan row for a clip that is not in the manifests (or whose cell draw
says "no noise", or whose split disagrees), a plan frozen to another corpus
set, a file id shared by two corpora, and any exception while processing a clip
stop the step and name the offenders. Nothing is skipped and retried silently.

Work is distributed over ``workers`` spawned processes (each builds its own
:class:`~autosqa.datagen.distortion.engine.InjectEngine` and calls ``setup()``
of every enabled distortion); the order of the records does not depend on the
number of workers, and neither does any sample: every clip has its own random
stream. ``shard=(i, n)`` (``--shard i/n``) splits a run over several nodes.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from autosqa.core.errors import AutoSQAError, ConfigError, ContractError
from autosqa.core.hashing import record_hash
from autosqa.core.ids import decide_cells, make_clip_id, speech_split_for
from autosqa.core.registry import load_plugins
from autosqa.core.rundir import RunDir
from autosqa.core.step import Step
from autosqa.datagen.distortion.engine import (
    CELL_KEYS,
    DROPPED_UNPLACEABLE,
    InjectEngine,
    InjectSettings,
    cell_of,
    read_settings,
)
from autosqa.datagen.noise_prep.config import format_ids, print_summary

__all__ = ["AUDIO_DIR", "STEP_NAME", "Inject", "InjectError", "default_workers"]

STEP_NAME = "inject"
AUDIO_DIR = "audio"
_STAT_THREADS = 16


class InjectError(AutoSQAError):
    """A clip could not be processed, or too many clips lost their planned noise. Names the clips."""


def default_workers() -> int:
    """Two less than the CPUs this process may use (at least one)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on every platform
        n = os.cpu_count() or 1
    return max(1, n - 2)


# -- worker processes --------------------------------------------------------------------------

_ENGINE: InjectEngine | None = None


def _init_worker(settings: InjectSettings, plugins: Sequence[str]) -> None:
    global _ENGINE
    import autosqa.builtins  # noqa: F401  (a spawned process starts with empty registries)

    if plugins:
        load_plugins(plugins)
    _ENGINE = InjectEngine(settings)
    _ENGINE.setup()


def _run_task(engine: InjectEngine, task: Mapping[str, Any]) -> dict[str, Any]:
    """One clip; an exception is returned as data so that the parent can name the clip (nothing is swallowed)."""
    try:
        return {"ok": engine.inject(task)}
    except Exception as exc:  # noqa: BLE001 - reported by the parent, which stops the step
        return {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}


def _pool_task(task: Mapping[str, Any]) -> dict[str, Any]:
    assert _ENGINE is not None, "worker not initialised"
    return _run_task(_ENGINE, task)


def _missing(paths: Mapping[str, Path]) -> list[str]:
    """Keys of ``paths`` whose file does not exist (checked with a small thread pool: network file systems)."""
    items = list(paths.items())
    with ThreadPoolExecutor(max_workers=_STAT_THREADS) as pool:
        found = list(pool.map(lambda kv: kv[1].is_file(), items))
    return [key for (key, _), ok in zip(items, found, strict=True) if not ok]


class Inject(Step):
    """The injection step; see the module docstring."""

    name = STEP_NAME
    config_section = ("cells", "noise", "distortion", "clip_id_prefix", "speech_split")
    gate_keys = ("noise.max_unplaceable",)  # not fingerprinted; re-evaluated on every run (core/step.py)
    gate_defaults = {"noise.max_unplaceable": 0.0}
    inputs = ("noise.plan", "noise.catalog")
    key_field = "file_id"
    batch_size = 256

    def __init__(self, run: RunDir, *, instance_id: str | None = None, workers: int = 1, plugins: Sequence[str] = ()):
        super().__init__(run, instance_id=instance_id)
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ConfigError(f"workers must be a positive integer, got {workers!r}")
        self.workers = workers
        self.plugins = [str(p) for p in plugins]
        self.settings = read_settings(run.config)
        if not self.settings.noise_enabled:
            self.inputs = ()  # a distortion-only run needs no noise pool
        self.batch_size = max(64, 16 * workers)
        self.engine = InjectEngine(self.settings)  # validates every plug-in entry; nothing heavy is imported yet
        self._pool: ProcessPoolExecutor | None = None
        self._roots: dict[str, Path] = {}
        self._source_roots: dict[str, Path] | None = None
        self._speech_files: dict[str, Path] = {}
        self._noise_files: dict[str, Path] = {}
        self._session: Counter[str] = Counter()

    # -- inputs ------------------------------------------------------------------------------

    def _manifest_paths(self) -> dict[str, Path]:
        from autosqa.datagen.corpus.config import run_corpus_codes
        from autosqa.datagen.corpus.scan import final_manifest_path

        codes = run_corpus_codes(self.rundir)
        paths = {code: final_manifest_path(self.rundir, code) for code in codes}
        absent = [code for code, path in paths.items() if not path.is_file()]
        if absent:
            raise ContractError(
                f"step '{self.step_name}': no final manifest for corpus {absent} ({paths[absent[0]]}); run "
                "'autosqa datagen corpus scan' (and 'datagen filter select' for a corpus with a filtering block) "
                "first, or write manifests/<CODE>.json by hand"
            )
        return paths

    def external_files(self) -> dict[str, Path]:
        # Plug-in files (distortions, the placement) are added by the framework from the fingerprinted sections.
        return {f"manifest:{code}": path for code, path in self._manifest_paths().items()}

    def _plan(self, manifest_ids: Mapping[str, set[str]]) -> dict[tuple[str, str], dict]:
        """``{(code, file_id): noise assignment}`` from ``noise.plan`` joined with ``noise.catalog``."""
        from autosqa.datagen.corpus.config import run_corpus_codes

        state = self.rundir.read_state("noise.plan")
        sections = (state.config_snapshot or {}).get("sections", {}) if state is not None else {}
        frozen = ((sections.get("noise_prep.plan") or {}).get("sampling") or {}).get("corpus_codes")
        declared = run_corpus_codes(self.rundir)
        if not isinstance(frozen, list) or sorted(frozen) != sorted(declared):
            raise ContractError(
                f"step '{self.step_name}': the sampling plan is frozen to the corpora {frozen}, but this run has "
                f"{declared}; re-run 'autosqa datagen noise plan' for this corpus set"
            )
        catalog = {rec["clip_id"]: rec for rec in self.rundir.iter_records("noise.catalog")}
        plan: dict[tuple[str, str], dict] = {}
        strangers: list[str] = []
        no_catalog: list[str] = []
        absolute: list[str] = []
        for row in self.rundir.iter_records("noise.plan"):
            code, _, fid = row["sample_id"].partition(":")
            if fid not in manifest_ids.get(code, ()):
                strangers.append(row["sample_id"])
                continue
            clip = catalog.get(row["noise_clip_id"])
            if clip is None:
                no_catalog.append(f"{row['sample_id']} -> {row['noise_clip_id']}")
                continue
            plan[(code, fid)] = {
                "speech_split": row["speech_split"],
                "event": {
                    "label": row["label"],
                    "category": row["category"],
                    "label_id": row["label_id"],
                    "source": clip["source"],
                    "noise_clip_id": row["noise_clip_id"],
                    "src_path": clip["file_path"],  # relative to the source root, never absolute (checked below)
                },
            }
            if not isinstance(clip["file_path"], str) or Path(clip["file_path"]).is_absolute():
                absolute.append(f"{row['noise_clip_id']} ({clip['file_path']})")
        problems = []
        if strangers:
            problems.append(f"{len(strangers)} plan row(s) name a clip that is in no manifest: {format_ids(strangers)}")
        if no_catalog:
            problems.append(f"{len(no_catalog)} plan row(s) name a noise clip that is not in the catalog: {format_ids(no_catalog)}")
        if absolute:
            problems.append(
                f"{len(absolute)} catalog file_path(s) are absolute; the catalog stores paths relative to the source root "
                f"and src_path must never be absolute (re-run 'noise catalog'): {format_ids(absolute)}"
            )
        if problems:
            raise ContractError(f"step '{self.step_name}': plan, manifests and catalog disagree -- " + "; ".join(problems))
        return plan

    def iter_inputs(self) -> Iterator[dict]:
        from autosqa.datagen.corpus.config import corpus_audio_root
        from autosqa.datagen.corpus.manifest import read_manifest

        s = self.settings
        manifests = {}
        for code, path in self._manifest_paths().items():
            manifest = read_manifest(path)
            if manifest.code != code:
                raise ContractError(f"manifest {path} declares corpus code {manifest.code!r}, expected {code!r} from its file name")
            manifests[code] = manifest
            # The clean root comes from run.yaml (the same helper the labelers use); the manifest must agree.
            root = corpus_audio_root(self.rundir, code)
            declared = manifest.resolve_root(path.parent)
            if declared.resolve() != root.resolve():
                raise ContractError(
                    f"step '{self.step_name}': manifest {path} says audio_root {manifest.audio_root!r} "
                    f"({declared}), but corpora.{code}.audio_root of run.yaml resolves to {root}; edit one of them so that "
                    "every stage reads the clean audio from the same place"
                )
            self._roots[code] = root
        plan = self._plan({code: {c.file_id for c in m.clips} for code, m in manifests.items()}) if s.noise_enabled else {}

        owner: dict[str, str] = {}
        shared: list[str] = []
        not_noisy: list[str] = []
        no_plan_row: list[str] = []
        wrong_split: list[str] = []
        rows: list[dict] = []
        for code, manifest in manifests.items():
            for clip in manifest.clips:
                fid = clip.file_id
                if fid in owner:
                    shared.append(f"{fid} ({owner[fid]}, {code})")
                    continue
                owner[fid] = code
                split = speech_split_for(code, fid, s.split_ratios, s.split_seed)
                assigned = plan.get((code, fid))
                draws_noise = decide_cells(fid, s.seed, s.cells)[0]
                if assigned is not None:
                    if not draws_noise:
                        not_noisy.append(f"{code}:{fid}")
                    if assigned["speech_split"] != split:
                        wrong_split.append(f"{code}:{fid} (plan {assigned['speech_split']}, here {split})")
                elif draws_noise and s.noise_enabled:
                    no_plan_row.append(f"{code}:{fid}")
                rows.append(
                    {
                        "file_id": fid,
                        "clip_id": make_clip_id(s.clip_id_prefix, code, fid, lang=manifest.language),
                        "corpus": code,
                        "language": manifest.language,
                        "split": split,
                        "audio_path": clip.audio_path,
                        "duration": clip.duration,
                        "meta": dict(clip.meta),
                        "noise": None if assigned is None else {"event": assigned["event"]},
                    }
                )
        problems = []
        if shared:
            problems.append(
                f"{len(shared)} file id(s) occur in two corpora (every later step joins records by file_id): {format_ids(shared)}"
            )
        if not_noisy:
            problems.append(
                f"{len(not_noisy)} plan row(s) are for clips whose cell draw says 'no noise' (the plan was made with "
                f"another seed or other cells): {format_ids(not_noisy)}"
            )
        if no_plan_row:
            problems.append(
                f"{len(no_plan_row)} clip(s) draw noise but have no row in the plan (the plan was made for other manifests, "
                f"another seed or other cells; re-run 'autosqa datagen noise plan'): {format_ids(no_plan_row)}"
            )
        if wrong_split:
            problems.append(f"{len(wrong_split)} plan row(s) carry another speech split than this run computes: {format_ids(wrong_split)}")
        if problems:
            raise ContractError(f"step '{self.step_name}': " + "; ".join(problems))
        if not rows:
            raise ContractError(f"step '{self.step_name}': the manifests list no clips")
        self._speech_files = {f"{r['corpus']}:{r['file_id']}": self._speech_path(r) for r in rows}
        self._noise_files = {r["noise"]["event"]["noise_clip_id"]: self._noise_path(r["noise"]["event"]) for r in rows if r["noise"] is not None}
        for row in rows:
            yield {**row, "_hash": record_hash(row)}

    # -- processing ----------------------------------------------------------------------------

    def _speech_path(self, rec: Mapping[str, Any]) -> Path:
        path = Path(rec["audio_path"])
        return path if path.is_absolute() else self._roots[rec["corpus"]] / path

    def _noise_path(self, event: Mapping[str, Any]) -> Path:
        """``<root of the event's source>/<src_path>``: the catalog's ``file_path`` is relative to the source root."""
        from autosqa.datagen.noise_prep.catalog import resolve_noise_path, source_roots

        if self._source_roots is None:
            self._source_roots = source_roots(self.rundir)
        return resolve_noise_path(self._source_roots, event["source"], event["src_path"], what=f"step '{self.step_name}': noise clip {event['noise_clip_id']}")

    def _degraded_rel(self, rec: Mapping[str, Any]) -> str:
        return str(Path("steps") / self.step_name / AUDIO_DIR / rec["corpus"] / f"{rec['clip_id']}.flac")

    def setup(self, cfg: dict, device: str | None) -> None:
        """Check every input file, load the backends here (early failure), then start the workers."""
        if not self._speech_files:
            for _ in self.iter_inputs():  # normally filled by run(); a direct caller gets the same checks
                pass
        gone = _missing(self._speech_files)
        gone_noise = _missing(self._noise_files)
        if gone or gone_noise:
            raise ContractError(
                f"step '{self.step_name}': {len(gone)} clean audio file(s) not found: {format_ids(gone) or '-'}; "
                f"{len(gone_noise)} planned noise file(s) not found: {format_ids(gone_noise) or '-'}"
            )
        self.engine.setup()
        rates = {int(r["sample_rate"]) for r in self.rundir.iter_records("noise.catalog")} if self.settings.noise_enabled else set()
        if rates - {self.settings.sample_rate}:
            self.engine.dsp.check_resampler()
        if self.workers > 1:
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(self.settings, self.plugins),
            )

    def _task(self, rec: Mapping[str, Any]) -> dict[str, Any]:
        noise = None
        if rec["noise"] is not None:
            noise = {**rec["noise"], "path": str(self._noise_path(rec["noise"]["event"]))}
        return {
            "file_id": rec["file_id"],
            "audio": str(self._speech_path(rec)),
            "out": str(self.rundir.path / self._degraded_rel(rec)),
            "noise": noise,
        }

    def process(self, batch: list[dict]) -> list[dict]:
        tasks = [self._task(rec) for rec in batch]
        try:
            if self._pool is None:
                results = [_run_task(self.engine, task) for task in tasks]
            else:
                results = list(self._pool.map(_pool_task, tasks, chunksize=4))
        except BaseException:
            self.close()
            raise
        failed = [(rec, res) for rec, res in zip(batch, results, strict=True) if "error" in res]
        if failed:
            self.close()
            rec, res = failed[0]
            raise InjectError(
                f"step '{self.step_name}': {len(failed)} clip(s) of this batch failed; first: clip '{rec['file_id']}' "
                f"({rec['corpus']}, {rec['audio_path']}): {res['error']}\n{res['traceback']}"
                f"failed clips: {format_ids([r['file_id'] for r, _ in failed])}. Nothing of this batch was recorded; "
                "fix the cause and run the step again (finished clips are kept)."
            )
        outputs = []
        unplaceable = []
        for rec, res in zip(batch, results, strict=True):
            done = res["ok"]
            if DROPPED_UNPLACEABLE in done["dropped"]:
                unplaceable.append(rec["file_id"])
            self._session["multichannel speech downmixed"] += done["n_channels"] > 1
            self._session["speech resampled"] += bool(done["resampled"])
            outputs.append(
                {
                    "file_id": rec["file_id"],
                    "clip_id": rec["clip_id"],
                    "corpus": rec["corpus"],
                    "language": rec["language"],
                    "split": rec["split"],
                    "cell": cell_of(done["events"]),
                    "audio_path": rec["audio_path"],
                    "duration": rec["duration"],
                    "meta": rec["meta"],
                    "degraded_path": self._degraded_rel(rec),
                    "audio_hash": done["audio_hash"],
                    "events": done["events"],
                    "dropped": done["dropped"],
                }
            )
        if unplaceable and self.settings.max_unplaceable <= 0.0:
            self.close()
            raise InjectError(
                f"step '{self.step_name}': {len(unplaceable)} clip(s) could not be given their planned noise (the "
                f"placement rejected every attempt): {format_ids(unplaceable)}. noise.max_unplaceable is 0; raise it "
                "in run.yaml to tolerate (and count) such clips (a gate is not fingerprinted: the step stays up to date "
                "and continues on the next run), or relax the placement."
            )
        return outputs

    def close(self) -> None:
        """Stop the worker processes (also called when a batch fails)."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    # -- summary ---------------------------------------------------------------------------------

    def finalize(self, records: list[dict]) -> None:
        try:
            self._finalize(records)
        finally:
            self.close()

    def _finalize(self, records: list[dict]) -> None:
        s = self.settings
        gone = _missing({r["file_id"]: self.rundir.path / r["degraded_path"] for r in records})
        if gone:
            raise ContractError(
                f"step '{self.step_name}': {len(gone)} record(s) name a degraded audio file that does not exist "
                f"(deleted after it was written?): {format_ids(gone)}. Re-run with --fresh."
            )
        cells = Counter(r["cell"] for r in records)
        noise_events = [e for r in records for e in r["events"] if e["type"] == "Noise"]
        per_label = Counter(e["label"] for r in records for e in r["events"] if e["type"] == "Distortion")
        unplaceable = [r["file_id"] for r in records if DROPPED_UNPLACEABLE in r["dropped"]]
        planned = len(noise_events) + len(unplaceable)
        share = len(unplaceable) / planned if planned else 0.0
        self.gate_measured["noise.max_unplaceable"] = share
        verdict = "ABORT" if share > s.max_unplaceable else "ok"
        hours = sum(float(r["duration"]) for r in records) / 3600.0
        lines = [
            f"records in: {len(records)}  out: {len(records)}  skipped: 0 (a clip that cannot be processed stops the step)",
            f"stale progress rows ignored: {self.n_stale_ignored}",
            "cells: " + ", ".join(f"{k} {cells.get(k, 0)}" for k in CELL_KEYS),
            f"noise events: {len(noise_events)}  distortion events: {sum(per_label.values())}",
            "distortions: " + (", ".join(f"{name} {per_label.get(name, 0)}" for name in self.engine.names) or "none enabled"),
            f"clips whose noise could not be placed: {len(unplaceable)} of {planned} ({share:.2%}); "
            f"noise.max_unplaceable {s.max_unplaceable:.2%} -> {verdict}" + (f" -- {format_ids(unplaceable)}" if unplaceable else ""),
            f"audio written: {len(records)} files, {hours:.2f} h under {self.step_dir / AUDIO_DIR}",
            f"workers: {self.workers}",
        ]
        lines.extend(f"this session: {what}: {n}" for what, n in self._session.items() if n)
        print_summary(self.step_name, lines)
        if share > s.max_unplaceable:
            raise InjectError(
                f"step '{self.step_name}': {len(unplaceable)} of {planned} clip(s) ({share:.2%}) could not be given their "
                f"planned noise, above noise.max_unplaceable {s.max_unplaceable:.2%}: {format_ids(unplaceable)}"
            )
