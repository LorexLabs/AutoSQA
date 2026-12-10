"""``data.val_small``: small, fixed subsets of the val rows for the evaluation during training.

Evaluating on the whole val split every few hundred steps is slow; the training
recipe evaluates on a few thousand rows instead. For each subset the rows of
``steps/<step>/val.jsonl`` are shuffled with ``random.Random(data.val_small.seed)``
and the first ``data.val_small.<subset>`` rows are kept, in the shuffled order:

====================  =====================================  =========================
subset                drawn from                              written to
====================  =====================================  =========================
``stage1``            ``steps/data.stage1/val.jsonl``          ``stage1.jsonl``
``stage2``            ``steps/data.stage2/val.jsonl``          ``stage2.jsonl``
====================  =====================================  =========================

Rows are drawn, not clips: a stage-1 subset mixes the tasks in their val
proportions. ``stage2`` is ``null`` (and there is no stage-2 subset) when the
dimensions declare no stage-2 dimension. Asking for more rows than val holds is
an error, not a silently smaller subset. One record per subset in
``records.jsonl`` lists the drawn row ids.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path

from autosqa.core.config import ConfigError
from autosqa.core.errors import ContractError
from autosqa.core.hashing import hash_obj, record_hash
from autosqa.core.io import atomic_open
from autosqa.core.rundir import RunDir
from autosqa.data.build import DataStep, rows_file
from autosqa.data.config import VAL_SMALL_SECTION, read_val_small
from autosqa.data.replay import read_row_lines
from autosqa.datagen.describe.config import dimensions_path, summary_block
from autosqa.dimensions import load_dimensions

__all__ = ["SUBSETS", "ValSmall"]

#: subset name -> the step whose val rows it is drawn from.
SUBSETS = {"stage1": "data.stage1", "stage2": "data.stage2"}


class ValSmall(DataStep):
    """``data.val_small``; see the module docstring."""

    name = "data.val_small"
    impl_version = 1
    config_section = VAL_SMALL_SECTION
    key_field = "subset"
    batch_size = 1

    def __init__(self, run: RunDir, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        has_stage2 = any(d.stage == 2 for d in load_dimensions(dimensions_path(run)))
        self.params = read_val_small(run, has_stage2=has_stage2)
        self.subsets = {k: v for k, v in SUBSETS.items() if self.params[k] is not None}
        self.inputs = tuple(self.subsets.values())
        self._ids: dict[str, list[str]] = {}

    def outputs(self) -> dict[str, Path]:
        return {subset: rows_file(self.rundir, self.step_name, subset) for subset in self.subsets}

    def iter_inputs(self) -> Iterator[dict]:
        for subset, step in self.subsets.items():
            ids = [rid for rid, _ in read_row_lines(rows_file(self.rundir, step, "val"))]
            self._ids[subset] = ids
            row = {"subset": subset, "source_step": step, "n_source": len(ids), "source_digest": hash_obj(ids)}
            yield {**row, "_hash": record_hash(row)}

    def process(self, batch: list[dict]) -> list[dict]:
        out = []
        for rec in batch:
            subset = rec["subset"]
            ids = self._ids[subset]
            size = self.params[subset]
            if size > len(ids):
                raise ConfigError(
                    f"asks for {size} rows, but {rec['source_step']} has only {len(ids)} val rows; lower it",
                    path=f"{VAL_SMALL_SECTION}.{subset}",
                    source=str(self.rundir.run_yaml),
                )
            order = list(range(len(ids)))
            random.Random(self.params["seed"]).shuffle(order)
            out.append(
                {
                    "subset": subset,
                    "source_step": rec["source_step"],
                    "size": size,
                    "n_source": len(ids),
                    "ids": [ids[i] for i in order[:size]],
                }
            )
        return out

    def finalize(self, records: list[dict]) -> None:
        items = []
        for rec in records:
            lines = dict(read_row_lines(rows_file(self.rundir, rec["source_step"], "val")))
            missing = [rid for rid in rec["ids"] if rid not in lines]
            if missing:
                raise ContractError(
                    f"step '{self.step_name}': {len(missing)} drawn row(s) are no longer in {rec['source_step']}/val.jsonl"
                )
            path = rows_file(self.rundir, self.step_name, rec["subset"])
            with atomic_open(path, "w") as fh:
                fh.writelines(lines[rid] for rid in rec["ids"])
            items.append((rec["subset"], f"{rec['size']} of {rec['n_source']} val rows -> {path}"))
        items += [("seed", self.params["seed"]), ("stale progress rows ignored", self.n_stale_ignored)]
        print(summary_block(self.step_name, items), flush=True)
