"""``dataset``: the final records -- every ``extract`` record joined with its description.

Record = the ``extract`` record plus the description, stored under the name of
the stage-2 text dimension (``description`` in the shipped dimensions) through
that dimension's ``kind.store()``.

Where the description comes from: the ``describe.collect`` record of the clip,
replaced by its ``describe.regenerate`` record when that step exists (it holds
only the clips collect dropped). **A clip without a usable description is
absent from** ``dataset``; every absent clip is listed with its reasons in
``steps/dataset/dataset_report.json``, and the share of absent clips is gated by
``describe.collect.max_dropped`` (fraction, package default 0): above it the
step stops and names the two ways on -- ``datagen describe regenerate``, or a
higher threshold.

A run whose dimensions declare **no** stage-2 text dimension has nothing to
describe: the ``describe`` steps refuse to run, and ``dataset`` is a copy of
``extract`` (input ``extract`` only).

The step is whole-set only in the sense that the gate looks at all clips; each
record is independent, so it resumes per record like any other step.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.core.hashing import record_hash
from autosqa.core.io import atomic_write_json
from autosqa.core.rundir import FileView, RunDir
from autosqa.core.step import Step
from autosqa.datagen.describe.base import DescribeError, strip_bookkeeping
from autosqa.datagen.describe.config import (
    COLLECT_DEFAULTS,
    COLLECT_SECTION,
    dimensions_path,
    format_ids,
    fraction,
    read_section,
    run_dimensions,
    summary_block,
    text_dimension,
)
from autosqa.datagen.describe.validate import STATUS_DROPPED
from autosqa.dimensions import kind_of
from autosqa.dimensions.views import DATAGEN_VIEW

__all__ = ["REPORT_FILE", "DatasetStep"]

REPORT_FILE = "dataset_report.json"
COLLECT_STEP = "describe.collect"
REGENERATE_STEP = "describe.regenerate"


class DatasetStep(Step):
    """Join ``extract`` with the final descriptions; see the module docstring."""

    name = "dataset"
    impl_version = 1
    key_field = "id"
    batch_size = 2000

    def __init__(self, run: RunDir, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        self.dims = run_dimensions(run)
        self.text_dim = text_dimension(self.dims, source=str(dimensions_path(run)))
        self.max_dropped = 0.0
        if self.text_dim is None:
            self.inputs = ("extract",)
            self.config_section = None
        else:
            cfg = read_section(run, COLLECT_SECTION, COLLECT_DEFAULTS, required=False)
            self.max_dropped = fraction(cfg["max_dropped"], path=f"{COLLECT_SECTION}.max_dropped")
            self.config_section = COLLECT_SECTION
            # The gate: not fingerprinted, recorded in the sidecar and re-evaluated on every run (core/step.py).
            self.gate_keys = (f"{COLLECT_SECTION}.max_dropped",)
            self.gate_defaults = {self.gate_keys[0]: 0.0}
            has_regenerate = run.read_state(REGENERATE_STEP) is not None
            self.inputs = ("extract", COLLECT_STEP, REGENERATE_STEP) if has_regenerate else ("extract", COLLECT_STEP)
        self._absent: dict[str, list[str]] = {}
        self._n_extract = 0
        self._n_regenerated = 0

    def external_files(self) -> dict[str, Path | FileView]:
        return {"dimensions": FileView(dimensions_path(self.rundir), DATAGEN_VIEW)}

    def outputs(self) -> dict[str, Path]:
        return {"report": self.step_dir / REPORT_FILE}

    # -- join -----------------------------------------------------------------------------------------

    def _final_descriptions(self, ids: set[str]) -> dict[str, dict[str, Any]]:
        final: dict[str, dict[str, Any]] = {}
        for rec in self.rundir.iter_records(COLLECT_STEP):
            final[rec["id"]] = rec
        unknown = sorted(set(final) - ids)
        missing = sorted(ids - set(final))
        if unknown or missing:
            raise ContractError(
                f"step '{self.step_name}': '{COLLECT_STEP}' and 'extract' disagree: {len(missing)} clip(s) without a collect "
                f"record ({format_ids(missing)}); {len(unknown)} collect record(s) for unknown clips ({format_ids(unknown)})"
            )
        self._n_regenerated = 0
        if REGENERATE_STEP in self.inputs:
            for rec in self.rundir.iter_records(REGENERATE_STEP):
                was = final.get(rec["id"])
                if was is None or was["status"] != STATUS_DROPPED:
                    raise ContractError(
                        f"step '{self.step_name}': '{REGENERATE_STEP}' holds clip '{rec['id']}', which '{COLLECT_STEP}' did not drop"
                    )
                final[rec["id"]] = rec
                self._n_regenerated += 1
        return final

    def iter_inputs(self) -> Iterator[dict]:
        extract = list(self.rundir.iter_records("extract"))
        bad = [str(rec.get("file_id", f"#{i}")) for i, rec in enumerate(extract) if not isinstance(rec.get("id"), str)]
        if bad:
            raise ContractError(f"step '{self.step_name}': {len(bad)} 'extract' record(s) lack a string 'id': {format_ids(bad)}")
        self._n_extract = len(extract)
        self._absent = {}
        if self.text_dim is None:
            yield from extract
            return
        name = self.text_dim.name
        clash = [rec["id"] for rec in extract if name in rec]
        if clash:
            raise ContractError(
                f"step '{self.step_name}': {len(clash)} 'extract' record(s) already carry the field '{name}' of the text "
                f"dimension: {format_ids(clash)}"
            )
        final = self._final_descriptions({rec["id"] for rec in extract})
        for rec in extract:
            outcome = final[rec["id"]]
            if outcome["status"] == STATUS_DROPPED or not outcome["description"]:
                self._absent[rec["id"]] = list(outcome["reasons"]) or ["no description"]
                continue
            row = {**strip_bookkeeping(rec), name: outcome["description"]}
            yield {**row, "_hash": record_hash(row)}
        self._check_gate()

    def _check_gate(self) -> None:
        share = len(self._absent) / self._n_extract if self._n_extract else 0.0
        if self.gate_keys:
            self.gate_measured[self.gate_keys[0]] = share
        if share > self.max_dropped:
            reasons = Counter(reason for rs in self._absent.values() for reason in rs)
            raise DescribeError(
                f"step '{self.step_name}': {len(self._absent)} of {self._n_extract} clip(s) ({share:.4%}) have no usable "
                f"description, above {COLLECT_SECTION}.max_dropped = {self.max_dropped:.4%}: {format_ids(list(self._absent))}. "
                f"Reasons: {dict(reasons.most_common())}. Retry them with 'autosqa datagen describe regenerate', or accept "
                f"the loss by raising {COLLECT_SECTION}.max_dropped in run.yaml (a gate is not fingerprinted: nothing becomes stale)."
            )

    def process(self, batch: list[dict]) -> list[dict]:
        if self.text_dim is None:
            return [strip_bookkeeping(rec) for rec in batch]
        name, kind = self.text_dim.name, kind_of(self.text_dim)
        outputs = []
        for rec in batch:
            row = strip_bookkeeping(rec)
            row[name] = kind.store(row[name], self.text_dim)
            outputs.append(row)
        return outputs

    def finalize(self, records: list[dict]) -> None:
        share = len(self._absent) / self._n_extract if self._n_extract else 0.0
        report = {
            "step": self.step_name,
            "text_dimension": self.text_dim.name if self.text_dim else None,
            "n_extract": self._n_extract,
            "n_dataset": len(records),
            "n_absent": len(self._absent),
            "absent_share": share,
            "max_dropped": self.max_dropped,
            "n_from_regenerate": self._n_regenerated,
            "absent": self._absent,
            "absent_reasons": dict(Counter(r for rs in self._absent.values() for r in rs).most_common()),
        }
        atomic_write_json(self.step_dir / REPORT_FILE, report)
        items: list[tuple[str, Any]] = [
            ("text dimension", self.text_dim.name if self.text_dim else "none declared: dataset = extract"),
            ("inputs", ", ".join(self.inputs)),
            ("records in / out", f"{self._n_extract} / {len(records)}"),
            ("clips without a description", f"{len(self._absent)} ({share:.4%}); {COLLECT_SECTION}.max_dropped = {self.max_dropped:.4%} -> ok"),
            ("descriptions from describe.regenerate", self._n_regenerated),
            ("stale progress rows ignored", self.n_stale_ignored),
            ("report", str(self.step_dir / REPORT_FILE)),
        ]
        notes = [f"absent {rid}: {', '.join(reasons)}" for rid, reasons in list(self._absent.items())[:20]]
        if len(self._absent) > 20:
            notes.append(f"... {len(self._absent) - 20} more, all listed in the report")
        print(summary_block(self.step_name, items, notes), flush=True)
