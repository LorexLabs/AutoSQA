"""``data.stage1`` and ``data.stage2``: the training rows of every clip, one file per speech split.

``data.stage1`` writes one row per (clip, stage-1 dimension), the dimensions in
the order of the dimensions file; ``data.stage2`` writes one row per clip for
the stage-2 text dimension (the description). Each step writes
``steps/<step>/{train,val,test}.jsonl`` (the clip's ``split`` decides the file;
rows follow the record order, then the dimension order) and one record per
clip in ``records.jsonl``::

    {"id": "<clip id>", "split": "train", "audio_path": "steps/inject/audio/...", "duration": 14.2,
     "targets": {"Overall": "3.7", "Noise": "3.3", ...}}

**Where the clips come from.** ``data.stage1`` reads ``extract``, ``data.stage2``
reads ``dataset``. A stage-1 row needs no description, so stage-1 data can be
built, and a model trained, before (or without) the description stage; and a
clip whose description was dropped (allowed only when
``describe.collect.max_dropped`` was raised above 0) keeps its stage-1 rows and
has no stage-2 row. With the default
``max_dropped: 0`` both steps hold the same clips.

**Audio paths.** Rows carry the record's ``audio_path``, relative to the run
directory: nothing machine-specific is stored under ``steps/``, so a copied or
moved run stays valid. ``autosqa data export`` writes the files ms-swift reads,
with absolute paths (:mod:`autosqa.data.export`).

**What is fingerprinted.** The upstream records and the dimensions file through
the training view of the step's stage (:mod:`autosqa.dimensions.views`), which
includes the checksum of every plug-in file a declaration of that stage names
(a ``./file.py`` kind or target formatter): editing a stage-1 question, a
``task_id``, a target template or such a plug-in makes ``data.stage1`` STALE
(and ``data.replay`` / ``data.val_small``, which read its rows), a stage-2 edit
``data.stage2``; nothing above them.

**Fail loud.** A clip whose ``split`` is not train/val/test, whose audio file is
missing, or for which a dimension yields no target stops the step with the
offending clip ids (first 20 and the count). Nothing can legitimately be
missing here: ``extract`` already dropped (and gated with ``data.max_missing``)
the clips without a value, and ``dataset`` the clips without a description, so
a missing value is a broken record, not a second gate.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from autosqa.core.config import ConfigError
from autosqa.core.errors import ContractError, StaleUpstreamError
from autosqa.core.io import atomic_open
from autosqa.core.rundir import FileView, RunDir
from autosqa.core.step import Step
from autosqa.data.config import check_data_section
from autosqa.data.rows import SPLITS, chat_row, clip_targets, dump_row, row_id
from autosqa.datagen.describe.config import dimensions_path, format_ids, summary_block
from autosqa.dimensions import DimensionSpec, load_dimensions
from autosqa.dimensions.views import TRAINING_VIEWS

__all__ = ["RECORD_FIELDS", "RowsStep", "Stage1Rows", "Stage2Rows", "rows_file"]

#: Fields every input record must carry (besides the dimension values).
RECORD_FIELDS = ("id", "split", "audio_path", "duration")

#: The command that produces each step a ``data.*`` step reads (printed when an input is not usable).
COMMANDS = {
    "extract": "autosqa datagen label extract --run {run}",
    "dataset": "autosqa datagen dataset --run {run}",
    "data.stage1": "autosqa data stage1 --run {run}",
    "data.stage2": "autosqa data stage2 --run {run}",
}


def rows_file(run: RunDir, step: str, name: str) -> Path:
    """``steps/<step>/<name>.jsonl``: a row file a ``data.*`` step writes."""
    return run.step_dir(step) / f"{name}.jsonl"


class DataStep(Step):
    """What the ``data.*`` steps share: the ``data:`` section check and a hint when an input is not usable."""

    def __init__(self, run: RunDir, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        check_data_section(run)

    def collect_inputs(self):
        try:
            return super().collect_inputs()
        except StaleUpstreamError as exc:
            hint = COMMANDS.get(exc.input_step)
            if hint is None:
                raise
            raise StaleUpstreamError(exc.step, exc.input_step, f"{exc.reason}. Run: {hint.format(run=self.rundir.path)}") from None


class RowsStep(DataStep):
    """One record and ``len(dims)`` rows per input clip; see the module docstring. Subclasses set ``stage``."""

    stage: ClassVar[int]
    source_step: ClassVar[str]
    key_field = "id"
    batch_size = 0  # whole set: every problem is listed with all its clip ids at once (the build is cheap)
    config_section = None

    def __init__(self, run: RunDir, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        self.dimensions_path = dimensions_path(run)
        self.dims: list[DimensionSpec] = [d for d in load_dimensions(self.dimensions_path) if d.stage == self.stage]
        if not self.dims:
            raise ConfigError(
                f"the dimensions file declares no stage-{self.stage} dimension, so '{self.name}' has no rows to build",
                path="dimensions",
                source=str(self.dimensions_path),
            )
        self.inputs = (self.source_step,)
        self.questions = {spec.task_id: spec.question for spec in self.dims}

    def external_files(self) -> dict[str, Path | FileView]:
        return {"dimensions": FileView(self.dimensions_path, TRAINING_VIEWS[self.stage])}

    def outputs(self) -> dict[str, Path]:
        return {split: rows_file(self.rundir, self.step_name, split) for split in SPLITS}

    def audio_exists(self, audio_path: str) -> bool:
        """Whether a record's audio file exists (``audio_path`` relative to the run directory)."""
        return self.rundir.absolutize(audio_path).is_file()

    # -- rows ----------------------------------------------------------------------------

    def process(self, batch: list[dict]) -> list[dict]:
        lacking: dict[str, list[str]] = defaultdict(list)
        bad_split: list[str] = []
        bad_duration: list[str] = []
        no_audio: list[str] = []
        no_target: dict[str, list[str]] = defaultdict(list)
        out: list[dict] = []
        for rec in batch:
            clip = rec["id"]
            absent = [f for f in RECORD_FIELDS if f not in rec]
            for field in absent:
                lacking[field].append(clip)
            if absent:
                continue
            if rec["split"] not in SPLITS:
                bad_split.append(f"{clip} ({rec['split']!r})")
            duration = rec["duration"]
            if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not duration > 0:
                bad_duration.append(f"{clip} ({duration!r})")
            if not self.audio_exists(rec["audio_path"]):
                no_audio.append(f"{clip} ({rec['audio_path']})")
            targets, problems = clip_targets(rec, self.dims)
            for dim, why in problems.items():
                no_target[dim].append(f"{clip}: {why}")
            out.append(
                {
                    "id": clip,
                    "split": rec["split"],
                    "audio_path": rec["audio_path"],
                    "duration": duration,
                    "targets": targets,
                }
            )
        errors = [f"{len(ids)} record(s) of '{self.source_step}' lack the field '{f}': {format_ids(ids)}" for f, ids in lacking.items()]
        if bad_split:
            errors.append(f"{len(bad_split)} clip(s) have a split that is not one of {list(SPLITS)}: {format_ids(bad_split)}")
        if bad_duration:
            errors.append(f"{len(bad_duration)} clip(s) have no positive duration: {format_ids(bad_duration)}")
        if no_audio:
            errors.append(
                f"{len(no_audio)} clip(s) have no audio file in the run directory {self.rundir.path}: {format_ids(no_audio)}"
            )
        for dim, ids in no_target.items():
            errors.append(
                f"dimension '{dim}': {len(ids)} clip(s) yield no target: {format_ids(ids)}. '{self.source_step}' should "
                "never let such a clip through (extract drops clips without a value, dataset clips without a description): "
                "the records were not written by the pipeline, or the dimensions file changed without re-running extract"
            )
        errors.extend(self._duplicate_row_ids(out))
        if errors:
            raise ContractError(f"step '{self.step_name}': cannot build the training rows:\n  - " + "\n  - ".join(errors))
        return out

    def _duplicate_row_ids(self, records: Sequence[Mapping[str, Any]]) -> list[str]:
        seen: Counter[str] = Counter(row_id(rec["id"], task) for rec in records for task in rec["targets"])
        dup = sorted(rid for rid, n in seen.items() if n > 1)
        if not dup:
            return []
        return [
            f"{len(dup)} row id(s) occur more than once (a clip id that ends in '_<task_id>' of another clip?): {format_ids(dup)}"
        ]

    def finalize(self, records: list[dict]) -> None:
        rows: Counter[str] = Counter()
        clips: Counter[str] = Counter()
        seconds: Counter[str] = Counter()
        for split in SPLITS:
            with atomic_open(rows_file(self.rundir, self.step_name, split), "w") as fh:
                for rec in records:
                    if rec["split"] != split:
                        continue
                    clips[split] += 1
                    seconds[split] += float(rec["duration"])
                    for task, target in rec["targets"].items():
                        fh.write(dump_row(chat_row(row_id(rec["id"], task), rec["audio_path"], self.questions[task], target)))
                        fh.write("\n")
                        rows[split] += 1
        items: list[tuple[str, Any]] = [
            ("input", f"{self.source_step} ({len(records)} clips)"),
            ("tasks", ", ".join(self.questions)),
        ]
        for split in SPLITS:
            items.append((split, f"{clips[split]} clips, {seconds[split] / 3600:.2f} h, {rows[split]} rows"))
        items += [
            ("stale progress rows ignored", self.n_stale_ignored),
            ("files", str(self.step_dir / "{train,val,test}.jsonl") + "  (audio paths relative to the run directory)"),
            ("next", f"autosqa data export --run {self.rundir.path}  (absolute audio paths for training)"),
        ]
        print(summary_block(self.step_name, items), flush=True)


class Stage1Rows(RowsStep):
    """``data.stage1``: one row per (clip, stage-1 dimension), from the ``extract`` records."""

    name = "data.stage1"
    impl_version = 1
    stage = 1
    source_step = "extract"


class Stage2Rows(RowsStep):
    """``data.stage2``: one row per clip for the stage-2 text dimension, from the ``dataset`` records."""

    name = "data.stage2"
    impl_version = 1
    stage = 2
    source_step = "dataset"
