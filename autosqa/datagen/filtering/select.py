"""``filtering.select@<CODE>``: join the scan with the labelers' scores and apply the rule chain.

Inputs are ``corpus.scan@<CODE>`` and one labeler step per id listed under
``filtering.<CODE>.labelers`` in ``run.yaml``, named ``label.<id>@<CODE>``
(:func:`label_step_name`). Each labeler's ``records.jsonl`` is keyed by
``file_id``; its score fields (everything except ``file_id``, the labeler's
``error`` bookkeeping field and the pipeline's ``_`` keys) are merged flat
into the clip record, so a rule addresses a score by the name the labeler
wrote (``distillmos``, ``dnsmos_ovrl``, ...). Join failures are errors that
list ids: a scanned clip without a label record, a label record for an
unknown clip, or two producers writing the same field.

A clip a labeler could not score (its ``error`` field is set) is **not
selected**: the labeler already enforced its own ``max_error_rate`` (default 0,
so by default such a run never completes), and a user who raised that
threshold has accepted that those clips are lost. They never reach a rule
(no rule may see a ``None`` score); they get ``dropped_by: "unscored"``, are
counted and listed in the summary and in ``selection_report.json``. The step's configuration section is
``filtering.<CODE>`` (the block ``run init`` copied out of the corpus
file), so editing a rule makes only this step (and its downstream) stale,
never the scan or the labelers.

The rule chain is a whole-set function, so this is a whole-set step
(``batch_size = 0``): ``process()`` sees every joined clip at once and emits
one record per input clip with ``selected`` (bool) and ``dropped_by`` (the
rule that removed it, or ``null``). When the step completes it writes

* ``manifests/<CODE>.json`` -- the selected clips, ``meta`` = scan meta plus
  the joined score fields (the scores travel with the manifest);
* ``steps/filtering.select@<CODE>/selection_report.json`` -- input/output
  counts and hours, per-rule counts and effective thresholds, and min/median
  of every ranking field over the selected set.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, ContractError
from autosqa.core.hashing import record_hash
from autosqa.core.io import atomic_write_json
from autosqa.core.rundir import RunDir
from autosqa.core.step import Step
from autosqa.datagen.corpus.config import CorpusConfig, corpus_config_for_run
from autosqa.datagen.corpus.manifest import ClipRecord, Manifest, format_id_list, total_hours, write_manifest
from autosqa.datagen.corpus.report import print_summary
from autosqa.datagen.corpus.scan import final_manifest_path, strip_bookkeeping
from autosqa.datagen.filtering.rules import ChainRule, build_chain, rank_value
from autosqa.datagen.labeling.base import ERROR_FIELD

__all__ = ["REPORT_FILE", "FilterSelectStep", "label_step_name", "scan_step_name"]

REPORT_FILE = "selection_report.json"
#: ``dropped_by`` value of a clip that a labeler could not score.
UNSCORED = "unscored"
_OUTPUT_KEYS = ("selected", "dropped_by")


def scan_step_name(code: str) -> str:
    return f"corpus.scan@{code}"


def label_step_name(labeler_id: str, code: str) -> str:
    """Step directory of labeler ``labeler_id`` run on the clean corpus ``code``."""
    return f"label.{labeler_id}@{code}"


class FilterSelectStep(Step):
    """Select the clips of one corpus (instance id = corpus code) from scan + label records."""

    name = "filtering.select"
    impl_version = 1
    config_section = None  # set per instance: filtering.<CODE>
    inputs = ()
    batch_size = 0

    def __init__(self, run: RunDir, *, instance_id: str | None = None, corpus: CorpusConfig | None = None):
        super().__init__(run, instance_id=instance_id)
        if not instance_id:
            raise ContractError("filtering.select needs the corpus code as its instance id (filtering.select@<CODE>)")
        self.corpus = corpus if corpus is not None else corpus_config_for_run(run, instance_id)
        if self.corpus.code != instance_id:
            raise ContractError(f"filtering.select@{instance_id} was given the configuration of corpus '{self.corpus.code}'")
        if self.corpus.filtering is None:
            raise ConfigError(
                f"corpus {self.corpus.code} has no 'filtering:' block, so there is nothing to select "
                "(corpus.scan already wrote the final manifest)",
                path="filtering",
                source=self.corpus.source_name,
            )
        self.filtering = self.corpus.filtering
        self.config_section = f"filtering.{self.corpus.code}"
        self.inputs = (scan_step_name(self.corpus.code), *[label_step_name(lid, self.corpus.code) for lid in self.filtering.labelers])
        self.chain: ChainRule = build_chain(
            self.filtering.rules, where=f"{self.config_section}.rules", base_dir=self.corpus.base_dir
        )
        self._joined: list[dict[str, Any]] = []
        self._selected_ids: set[str] | None = None
        self._dropped_by: dict[str, str] = {}
        self._unscored: dict[str, list[str]] = {}

    def outputs(self) -> dict[str, Path]:
        return {"manifest": final_manifest_path(self.rundir, self.corpus.code), "report": self.step_dir / REPORT_FILE}

    # -- join ----------------------------------------------------------------------------

    def iter_inputs(self) -> Iterator[dict]:
        scan_rows = [strip_bookkeeping(r) for r in self.rundir.iter_records(self.inputs[0])]
        ids = [r["file_id"] for r in scan_rows]
        id_set = set(ids)
        provenance: dict[str, str] = {}
        for key in scan_rows[0] if scan_rows else ():
            provenance[key] = self.inputs[0]
        joined = [dict(r) for r in scan_rows]
        by_id = {r["file_id"]: r for r in joined}
        unscored: dict[str, list[str]] = {}
        for step_name in self.inputs[1:]:
            label_rows: dict[str, dict] = {}
            dups: list[str] = []
            for rec in self.rundir.iter_records(step_name):
                fid = rec.get("file_id")
                if not isinstance(fid, str) or not fid:
                    raise ContractError(f"{step_name}: a record lacks 'file_id'")
                if fid in label_rows:
                    dups.append(fid)
                label_rows[fid] = rec
            if dups:
                raise ContractError(f"{step_name}: duplicate file_id(s): {format_id_list(sorted(set(dups)))}")
            unknown = sorted(set(label_rows) - id_set)
            if unknown:
                raise ContractError(
                    f"{step_name}: {len(unknown)} record(s) for clips that are not in {self.inputs[0]} "
                    f"(was the labeler run on another manifest?): {format_id_list(unknown)}"
                )
            missing = [fid for fid in ids if fid not in label_rows]
            if missing:
                raise ContractError(
                    f"{step_name}: no record for {len(missing)} scanned clip(s): {format_id_list(missing)}"
                )
            for fid in ids:
                reason = label_rows[fid].get(ERROR_FIELD)
                if reason is not None:
                    unscored.setdefault(fid, []).append(f"{step_name}: {reason}")
            clashes: list[str] = []
            for fid in ids:
                fields = {
                    k: v
                    for k, v in label_rows[fid].items()
                    if k not in ("file_id", ERROR_FIELD) and not (isinstance(k, str) and k.startswith("_"))
                }
                for key in fields:
                    owner = provenance.get(key)
                    if owner is not None and owner != step_name:
                        clashes.append(f"{key} ({owner} and {step_name})")
                    provenance[key] = step_name
                by_id[fid].update(fields)
            if clashes:
                raise ContractError(f"field(s) written by two producers: {format_id_list(sorted(set(clashes)))}")
        for key in _OUTPUT_KEYS:
            if key in provenance:
                raise ContractError(f"filtering.select@{self.corpus.code}: input field '{key}' collides with an output field")
        self._joined = joined
        self._unscored = unscored
        self._selected_ids = None
        for row in joined:
            yield {**row, "_hash": record_hash(row)}

    # -- selection -----------------------------------------------------------------------

    def _select(self) -> None:
        clips = [ClipRecord.from_flat(row) for row in self._joined if row["file_id"] not in self._unscored]
        kept = self.chain(clips)
        self._selected_ids = {c.file_id for c in kept}
        self._dropped_by = {fid: UNSCORED for fid in self._unscored}
        self._dropped_by.update(self.chain.dropped_by)

    def process(self, batch: list[dict]) -> list[dict]:
        if self._selected_ids is None:
            self._select()
        assert self._selected_ids is not None
        outputs = []
        for rec in batch:
            row = strip_bookkeeping(rec)
            fid = row["file_id"]
            outputs.append({**row, "selected": fid in self._selected_ids, "dropped_by": self._dropped_by.get(fid)})
        return outputs

    def finalize(self, records: list[dict]) -> None:
        if self._selected_ids is None:  # re-materialised without processing: rebuild the chain report
            self._select()
        selected_rows = [r for r in records if r["selected"]]
        clips = [ClipRecord.from_flat({k: v for k, v in r.items() if k not in _OUTPUT_KEYS}) for r in selected_rows]
        manifest = Manifest(
            code=self.corpus.code,
            language=self.corpus.language,
            audio_root=str(self.corpus.audio_root),
            clips=clips,
            audio=dict(self.corpus.audio),
        )
        path = final_manifest_path(self.rundir, self.corpus.code)
        digest = write_manifest(path, manifest)

        all_clips = [ClipRecord.from_flat({k: v for k, v in r.items() if k not in _OUTPUT_KEYS}) for r in records]
        rank_stats: dict[str, dict[str, float | None]] = {}
        for field in self.chain.rank_fields():
            values = [v for v in (rank_value(c, (field,)) for c in clips) if isinstance(v, (int, float))]
            rank_stats[field] = {
                "min": min(values) if values else None,
                "median": statistics.median(values) if values else None,
                "n": len(values),
            }
        dropped_counts: dict[str, int] = {}
        for r in records:
            if r["dropped_by"] is not None:
                dropped_counts[r["dropped_by"]] = dropped_counts.get(r["dropped_by"], 0) + 1
        unscored_ids = sorted(self._unscored)
        report = {
            "code": self.corpus.code,
            "labelers": list(self.filtering.labelers),
            "n_input": len(records),
            "n_unscored": len(unscored_ids),
            "unscored": {fid: self._unscored[fid] for fid in unscored_ids},
            "n_output": len(clips),
            "hours_input": total_hours(all_clips),
            "hours_output": manifest.hours,
            "dropped_by": dropped_counts,
            "rules": self.chain.report.get("rules", []),
            "rank_score_stats": rank_stats,
            "manifest": str(path),
            "manifest_sha256": digest,
        }
        atomic_write_json(self.step_dir / REPORT_FILE, report)
        items: list[tuple[str, Any]] = [
            ("labelers joined", ", ".join(self.filtering.labelers) or "(none)"),
            ("records in / out", f"{len(records)} / {len(clips)}"),
            (
                "not scored (dropped before the rules)",
                f"{len(unscored_ids)}" + (f": {format_id_list(unscored_ids)}" if unscored_ids else ""),
            ),
            ("stale progress rows ignored", self.n_stale_ignored),
            ("hours in / out", f"{report['hours_input']:.2f} / {report['hours_output']:.2f}"),
        ]
        for step in report["rules"]:
            thr = step["report"].get("threshold")
            extra = f", threshold {thr}" if thr is not None else ""
            items.append((f"rule {step['rule']}", f"{step['n_in']} -> {step['n_out']} ({step['hours_out']:.2f} h{extra})"))
        for field, st in rank_stats.items():
            items.append((f"{field} (selected)", f"min {st['min']}, median {st['median']}"))
        items.append(("manifest", f"{path} (sha256 {digest[:12]})"))
        items.append(("report", str(self.step_dir / REPORT_FILE)))
        print_summary(f"filtering.select@{self.corpus.code}", items)
