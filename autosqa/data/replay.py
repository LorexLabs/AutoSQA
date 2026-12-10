"""``data.replay``: the stage-2 training mix = stage-2 train rows + a replay sample of stage-1 train rows.

Stage-2 training starts from the stage-1 model; without some stage-1 rows in the
mix it forgets how to score and label. The replay budget is measured in hours of
audio, per stage-1 task (``data.replay.hours_per_task``, 20 in the preset: 10
tasks x 20 h = 200 h next to about 1,000 h of descriptions):

1. for each stage-1 task, in the order of the dimensions file (task index ``i``):
   the train clips in ``data.stage1`` record order are shuffled with
   ``random.Random(seed + i)``, and rows of that task are taken in the shuffled
   order until their durations add up to at least ``hours_per_task`` hours (the
   row that crosses the budget is included);
2. the stage-2 train rows followed by the replay rows of task 0, 1, ... are
   shuffled together with ``random.Random(seed)`` into ``train.jsonl``.

Durations are the records' ``duration`` (seconds). The rows are copied verbatim
from ``steps/data.stage1/train.jsonl`` and ``steps/data.stage2/train.jsonl``.

``records.jsonl`` holds one record per stage-1 task: the ids of its replay rows
in the order they were drawn, their number and hours. ``replay_report.json``
sums it up. A task whose train split holds fewer hours than requested is an
error (lower ``hours_per_task``), never a silently smaller replay.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from autosqa.core.config import ConfigError
from autosqa.core.errors import ContractError
from autosqa.core.hashing import hash_obj, record_hash
from autosqa.core.io import atomic_open, atomic_write_json
from autosqa.core.rundir import RunDir
from autosqa.data.build import DataStep, rows_file
from autosqa.data.config import REPLAY_SECTION, read_replay
from autosqa.data.rows import row_id
from autosqa.datagen.describe.config import dimensions_path, format_ids, summary_block
from autosqa.dimensions import load_dimensions

__all__ = ["REPORT_FILE", "ReplayMix", "read_row_lines"]

REPORT_FILE = "replay_report.json"


def read_row_lines(path: Path) -> list[tuple[str, str]]:
    """``[(row id, line with its newline)]`` of a row file, in file order."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rid = json.loads(line)["id"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ContractError(f"{path}: line {n} is not a training row: {exc}") from exc
            out.append((rid, line if line.endswith("\n") else line + "\n"))
    return out


class ReplayMix(DataStep):
    """``data.replay``; see the module docstring."""

    name = "data.replay"
    impl_version = 1
    config_section = REPLAY_SECTION
    inputs = ("data.stage1", "data.stage2")
    key_field = "task_id"
    batch_size = 1  # each task is drawn with its own generator: a per-task record resumes exactly

    def __init__(self, run: RunDir, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        if not any(d.stage == 2 for d in load_dimensions(dimensions_path(run))):
            raise ConfigError(
                "the dimensions declare no stage-2 dimension: there is no stage-2 training to mix stage-1 rows into",
                path="dimensions",
                source=str(run.run_yaml),
            )
        self.params = read_replay(run)
        self._train: list[tuple[str, float]] = []

    def outputs(self) -> dict[str, Path]:
        return {"train": rows_file(self.rundir, self.step_name, "train"), "report": self.step_dir / REPORT_FILE}

    def iter_inputs(self) -> Iterator[dict]:
        stage1 = list(self.rundir.iter_records("data.stage1"))
        tasks = list(stage1[0]["targets"]) if stage1 else []
        odd = [rec["id"] for rec in stage1 if list(rec["targets"]) != tasks]
        if odd:
            raise ContractError(
                f"step '{self.step_name}': {len(odd)} 'data.stage1' record(s) do not carry the tasks {tasks}: {format_ids(odd)}"
            )
        self._train = [(rec["id"], float(rec["duration"])) for rec in stage1 if rec["split"] == "train"]
        digest = hash_obj(self._train)
        for index, task in enumerate(tasks):
            row = {"task_id": task, "index": index, "n_train_clips": len(self._train), "train_digest": digest}
            yield {**row, "_hash": record_hash(row)}

    def process(self, batch: list[dict]) -> list[dict]:
        target = self.params["hours_per_task"] * 3600.0
        available = sum(d for _, d in self._train)
        out = []
        for rec in batch:
            task = rec["task_id"]
            if available < target:
                raise ConfigError(
                    f"task '{task}': the train split holds {available / 3600:.3f} h of stage-1 rows, less than the "
                    f"{self.params['hours_per_task']} h requested per task; lower it",
                    path=f"{REPLAY_SECTION}.hours_per_task",
                    source=str(self.rundir.run_yaml),
                )
            order = list(range(len(self._train)))
            random.Random(self.params["seed"] + int(rec["index"])).shuffle(order)
            picked: list[str] = []
            acc = 0.0
            for i in order:
                clip, duration = self._train[i]
                picked.append(row_id(clip, task))
                acc += duration
                if acc >= target:
                    break
            out.append({"task_id": task, "index": rec["index"], "rows": picked, "n_rows": len(picked), "hours": acc / 3600.0})
        return out

    def finalize(self, records: list[dict]) -> None:
        stage1 = dict(read_row_lines(rows_file(self.rundir, "data.stage1", "train")))
        stage2 = [line for _, line in read_row_lines(rows_file(self.rundir, "data.stage2", "train"))]
        missing = [rid for rec in records for rid in rec["rows"] if rid not in stage1]
        if missing:
            raise ContractError(
                f"step '{self.step_name}': {len(missing)} drawn row(s) are not in steps/data.stage1/train.jsonl: {format_ids(missing)}"
            )
        replay = [stage1[rid] for rec in sorted(records, key=lambda r: r["index"]) for rid in rec["rows"]]
        union = stage2 + replay
        random.Random(self.params["seed"]).shuffle(union)
        with atomic_open(rows_file(self.rundir, self.step_name, "train"), "w") as fh:
            fh.writelines(union)
        share = len(replay) / len(union) if union else 0.0
        report: dict[str, Any] = {
            "step": self.step_name,
            "hours_per_task": self.params["hours_per_task"],
            "seed": self.params["seed"],
            "stage2_rows": len(stage2),
            "replay_rows": len(replay),
            "rows": len(union),
            "replay_share": share,
            "tasks": {rec["task_id"]: {"rows": rec["n_rows"], "hours": rec["hours"]} for rec in records},
        }
        atomic_write_json(self.step_dir / REPORT_FILE, report)
        items: list[tuple[str, Any]] = [
            ("budget", f"{self.params['hours_per_task']} h per stage-1 task, seed {self.params['seed']}"),
        ]
        items += [(f"  {rec['task_id']}", f"{rec['n_rows']} rows, {rec['hours']:.2f} h") for rec in records]
        items += [
            ("stage-2 train rows", len(stage2)),
            ("replay rows", f"{len(replay)} ({share:.2%} of the mix)"),
            ("stale progress rows ignored", self.n_stale_ignored),
            ("file", str(rows_file(self.rundir, self.step_name, "train"))),
        ]
        print(summary_block(self.step_name, items), flush=True)
