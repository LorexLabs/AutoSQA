"""``extract``: join the injector's records with the labelers' outputs into one record per clip.

The step reads ``steps/inject`` and the ``steps/label.<id>`` of **every labeler
that some dimension's** ``source`` **names** -- not every configured labeler: a
labeler that only audits the audio (or only ranks the clean corpus) is not an
input, so re-running it never makes ``extract`` stale. For every clip it
resolves each stage-1 dimension of the run's dimensions file:

===================  =====================================================================
``source``           value
===================  =====================================================================
``<labeler>.<f>``    field ``f`` of the clip's record in ``steps/label.<labeler>``
``manifest.<col>``   ``meta[col]`` of the injector record (the manifest column travels there)
``inject.<type>``    the clip's events whose ``type`` is the dimension's ``event_type``
                     (``inject.noise`` for ``event_type: Noise``)
===================  =====================================================================

and stores it through the dimension kind's ``store()`` (rounding, label check).
The output record is the contract downstream stages read (``docs/dataset_records.md``)::

    id (= clip_id), file_id, corpus, language, split, cell, audio_path (= degraded_path), duration,
    <one key per stage-1 scalar / categorical dimension>, events[]

Events are stored ONCE, under ``events[]``; an event dimension is not copied
into a key of its own (``EventKind.select_events`` picks the events of its
``event_type`` from that list). An event dimension that declares a
``label_space`` (``{from: distortions}``: the distortions the run enables;
``{use: ...}``: a label-space factory, see ``docs/dimensions.md``) is checked
against it: an event whose label is not in the space stops the step, listing
the clip ids, so a renamed distortion class or a hand-written injector record
with a label the closed vocabulary does not know never reaches the dataset.
The tables a label space names are external files of the step.

Audio is neither copied nor renamed: the injector already wrote the final file names.

Missing values
    A clip has no value for a dimension when it has no record in the label
    step, when that record carries ``error``, when the value is null, or when
    the manifest column is absent or empty. Missing values are counted **per
    dimension**, with the ids and the reason. A dimension that declares
    ``allow_missing: true`` keeps the clip and stores ``None``. For any other
    dimension the share of clips without a value is gated by
    ``data.max_missing`` (fraction, default 0): above the gate the step aborts
    and lists the ids; within it the clips are **dropped** from the output,
    counted, printed and listed in ``steps/extract/extract_report.json``.

Everything else stops the run: an unknown ``source`` producer or a labeler that
does not provide the field (:class:`~autosqa.core.errors.ConfigError` when the
step is constructed), an input step that was not run (the message names the
command), injector records lacking a required field, a label record for a clip
the injector does not know, a value the kind refuses (a label outside
``labels``, a non-numeric score), two clips with the same ``id``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.config import ConfigError
from autosqa.core.errors import ContractError, StaleUpstreamError
from autosqa.core.hashing import record_hash
from autosqa.core.io import atomic_write_json
from autosqa.core.rundir import FileView, RunDir
from autosqa.core.step import Step
from autosqa.datagen.labeling.base import (
    DEFAULT_DEGRADED_STEP,
    ERROR_FIELD,
    NON_LABELER_PRODUCERS,
    format_ids,
    labeler_step_name,
    summary_block,
)
from autosqa.dimensions import (
    DimensionSpec,
    is_missing,
    kind_of,
    label_space_files_for,
    label_space_for,
    load_dimensions,
)
from autosqa.dimensions.views import DATAGEN_VIEW

__all__ = [
    "EXTRACT_STEP",
    "INJECT_FIELDS",
    "MAX_MISSING_KEY",
    "RECORD_FIELDS",
    "REPORT_FILE",
    "Extract",
    "event_type_slug",
    "inject_source_problems",
]

EXTRACT_STEP = "extract"
REPORT_FILE = "extract_report.json"
#: The gate on the share of clips that may lack a (not ``allow_missing``) dimension value.
MAX_MISSING_KEY = "data.max_missing"
#: Fields every injector record must carry (the inject record contract).
INJECT_FIELDS = ("file_id", "clip_id", "corpus", "language", "split", "cell", "degraded_path", "duration", "meta", "events")
#: Fixed fields of an extract record; a dimension may not use one of these names.
RECORD_FIELDS = ("id", "file_id", "corpus", "language", "split", "cell", "audio_path", "duration", "events")


def event_type_slug(event_type: str) -> str:
    """``Noise`` -> ``noise``, ``Packet Loss`` -> ``packet_loss``: how an event type is spelled in ``inject.<type>``."""
    return re.sub(r"[^a-z0-9]+", "_", event_type.lower()).strip("_")


def inject_source_problems(dims: Sequence[DimensionSpec]) -> list[str]:
    """Why an ``inject.<type>`` source cannot be resolved (empty: every one can).

    Only an event dimension can read the injector, and the part after the dot
    must be its ``event_type`` in lower case (:func:`event_type_slug`), so that
    the source line says what the dimension really selects.
    """
    problems = []
    for spec in dims:
        if spec.producer != "inject":
            continue
        event_type = spec.params.get("event_type")
        if not isinstance(event_type, str):
            problems.append(
                f"dimension '{spec.name}': source '{spec.source}' reads the injector's events, which needs an "
                "event dimension (params.event_type)"
            )
        elif spec.source_field != event_type_slug(event_type):
            problems.append(
                f"dimension '{spec.name}': source '{spec.source}' does not name its event_type '{event_type}'; "
                f"write source: inject.{event_type_slug(event_type)}"
            )
    return problems


def _strip(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if not (isinstance(k, str) and k.startswith("_"))}


class Extract(Step):
    """Whole-set join of ``inject`` with the label steps the dimensions read; see the module docstring."""

    name = EXTRACT_STEP
    impl_version = 1
    # `extract` takes no keys yet (kept so that the step has a section of its own); the dimensions path is a
    # single key of run.yaml; the dimensions FILE is fingerprinted through its datagen view (questions, task ids,
    # target texts, eval and qc are left out: they never change a record). `data.max_missing` is a
    # gate: not fingerprinted, recorded in the sidecar and re-evaluated on every run (core/step.py).
    config_section = ("extract", "dimensions")
    gate_keys = (MAX_MISSING_KEY,)
    gate_defaults = {MAX_MISSING_KEY: 0.0}
    inputs = ()  # per instance: inject + the label steps that some dimension reads
    key_field = "file_id"
    batch_size = 0

    def __init__(self, run: RunDir, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        from autosqa.datagen.corpus.config import resolve_run_path
        from autosqa.datagen.labeling.runner import labeler_problems

        source = str(run.run_yaml)
        unknown = sorted(self.cfg)
        if unknown:
            raise ConfigError(
                f"unknown key(s) {unknown}: the extract step takes no keys of its own (the dimensions come from "
                f"'dimensions', the tolerance for missing values from '{MAX_MISSING_KEY}')",
                path="extract",
                source=source,
            )
        self.dimensions_path: Path = resolve_run_path(run, run.config.require("dimensions", str), key="dimensions")
        self.dims: list[DimensionSpec] = [d for d in load_dimensions(self.dimensions_path) if d.stage == 1]
        if not self.dims:
            raise ConfigError("the dimensions file declares no stage-1 dimension; there is nothing to extract", path="dimensions", source=source)

        self.max_missing = self.gate_limit(MAX_MISSING_KEY)

        problems: list[str] = []
        labeler_ids: list[str] = []
        for spec in self.dims:
            if spec.name in RECORD_FIELDS:
                problems.append(f"dimension name '{spec.name}' is a fixed field of the extract record ({', '.join(RECORD_FIELDS)}); rename it")
            if spec.source is None:
                problems.append(f"dimension '{spec.name}' (stage 1) declares no source, so extract cannot fill it")
            elif spec.producer not in NON_LABELER_PRODUCERS and spec.producer not in labeler_ids:
                labeler_ids.append(str(spec.producer))
        problems.extend(inject_source_problems(self.dims))
        problems.extend(labeler_problems(run, self.dims))
        if problems:
            raise ConfigError(
                "the dimensions cannot be extracted from this run:\n  - " + "\n  - ".join(dict.fromkeys(problems)),
                path="dimensions",
                source=source,
            )
        self.labeler_ids = labeler_ids
        self.inputs = (DEFAULT_DEGRADED_STEP, *[labeler_step_name(lid) for lid in labeler_ids])
        self._join: dict[str, Any] | None = None
        # The closed vocabulary of every event dimension that declares one (built now: a broken declaration
        # surfaces before any input is read).
        self.spaces: dict[str, Any] = {}
        for spec in self.dims:
            if spec.params.get("label_space") is not None:
                self.spaces[spec.name] = label_space_for(spec, run)
        if any((spec.params.get("label_space") or {}).get("from") == "distortions" for spec in self.dims):
            # The vocabulary of `{from: distortions}` is the run's distortion list: part of this step's fingerprint.
            self.config_section = (*self.config_section, "distortion.subtypes")

    # -- Step declarations ---------------------------------------------------------------

    def external_files(self) -> dict[str, Path | FileView]:
        files: dict[str, Path | FileView] = {"dimensions": FileView(self.dimensions_path, DATAGEN_VIEW)}
        for spec in self.dims:
            files.update(label_space_files_for(spec, self.rundir))
        return files

    def outputs(self) -> dict[str, Path]:
        return {"report": self.step_dir / REPORT_FILE}

    def command_for(self, step: str) -> str:
        """The command that produces input step ``step``."""
        if step == DEFAULT_DEGRADED_STEP:
            return f"autosqa datagen inject run --run {self.rundir.path}"
        return f"autosqa datagen label run --run {self.rundir.path} --only {step.split('.', 1)[1]}"

    def collect_inputs(self):
        try:
            return super().collect_inputs()
        except StaleUpstreamError as exc:
            raise StaleUpstreamError(exc.step, exc.input_step, f"{exc.reason}. Run: {self.command_for(exc.input_step)}") from None

    # -- join ----------------------------------------------------------------------------

    def iter_inputs(self) -> Iterator[dict]:
        clips = [_strip(rec) for rec in self.rundir.iter_records(self.inputs[0])]
        self._check_inject(clips)
        ids = [clip["file_id"] for clip in clips]
        id_set = set(ids)
        label_rows = {lid: self._label_rows(lid, id_set) for lid in self.labeler_ids}

        missing: dict[str, dict[str, str]] = {spec.name: {} for spec in self.dims}  # dimension -> {file_id: reason}
        values: dict[str, dict[str, Any]] = {}
        for clip in clips:
            fid = clip["file_id"]
            row: dict[str, Any] = {}
            for spec in self.dims:
                value, reason = self._resolve(spec, clip, label_rows)
                if reason is not None:
                    missing[spec.name][fid] = reason
                    value = None
                row[spec.name] = value
            values[fid] = row

        n = len(clips)
        dropped: dict[str, list[str]] = {}
        over: list[str] = []
        self.gate_measured[MAX_MISSING_KEY] = 0.0  # the largest share of clips lacking one (gated) dimension
        for spec in self.dims:
            lacking = missing[spec.name]
            if not lacking or spec.params.get("allow_missing") is True:
                continue
            share = len(lacking) / n
            self.gate_measured[MAX_MISSING_KEY] = max(self.gate_measured[MAX_MISSING_KEY], share)
            if share > self.max_missing:
                shown = "; ".join(f"{fid}: {why}" for fid, why in list(lacking.items())[:20])
                more = f"; ... (+{len(lacking) - 20} more)" if len(lacking) > 20 else ""
                over.append(f"dimension '{spec.name}' <- {spec.source}: {len(lacking)} of {n} clip(s) ({share:.2%}) have no value: {shown}{more}")
            for fid, why in lacking.items():
                dropped.setdefault(fid, []).append(f"{spec.name}: {why}")
        if over:
            raise ContractError(
                f"step '{self.step_name}': missing values above {MAX_MISSING_KEY} = {self.max_missing:.2%}:\n  - "
                + "\n  - ".join(over)
                + f"\nFix the labeling (a failed clip carries its reason in steps/label.<id>/records.jsonl), declare "
                f"'allow_missing: true' on a dimension that may be absent, or raise {MAX_MISSING_KEY} in run.yaml to "
                "drop those clips (they are then listed in " + REPORT_FILE + "; a gate is not fingerprinted, so the "
                "step stays up to date and completes on the next run)."
            )

        kept = [clip for clip in clips if clip["file_id"] not in dropped]
        dup = [cid for cid, count in Counter(clip["clip_id"] for clip in kept).items() if count > 1]
        if dup:
            raise ContractError(f"step '{self.step_name}': {len(dup)} clip id(s) occur more than once in '{self.inputs[0]}': {format_ids(sorted(dup))}")
        self._join = {"n_input": n, "missing": missing, "dropped": dropped}
        for clip in kept:
            row = {"file_id": clip["file_id"], "clip": clip, "values": values[clip["file_id"]]}
            yield {**row, "_hash": record_hash(row)}

    def _check_inject(self, clips: list[dict[str, Any]]) -> None:
        step = self.inputs[0]
        if not clips:
            raise ContractError(f"step '{self.step_name}': input step '{step}' holds no records")
        problems: list[str] = []
        for index, clip in enumerate(clips):
            fid = clip.get("file_id")
            label = fid if isinstance(fid, str) and fid else f"record #{index}"
            lacking = [f for f in INJECT_FIELDS if f not in clip or (clip[f] is None and f not in ("meta", "events"))]
            if lacking:
                problems.append(f"{label}: lacks {lacking}")
                continue
            if not isinstance(clip["meta"], Mapping) and clip["meta"] is not None:
                problems.append(f"{label}: 'meta' is not a mapping")
            events = clip["events"]
            if events is not None and (not isinstance(events, list) or not all(isinstance(ev, Mapping) and isinstance(ev.get("type"), str) for ev in events)):
                problems.append(f"{label}: 'events' must be a list of mappings with a 'type'")
        if problems:
            raise ContractError(
                f"step '{self.step_name}': {len(problems)} record(s) of '{step}' do not follow the injector record "
                f"contract ({', '.join(INJECT_FIELDS)}): {format_ids(problems)}"
            )

    def _label_rows(self, labeler_id: str, known: set[str]) -> dict[str, dict[str, Any]]:
        step = labeler_step_name(labeler_id)
        rows: dict[str, dict[str, Any]] = {}
        duplicated: list[str] = []
        for index, rec in enumerate(self.rundir.iter_records(step)):
            fid = rec.get("file_id")
            if not isinstance(fid, str) or not fid:
                raise ContractError(f"{step}: record #{index} lacks 'file_id'")
            if fid in rows:
                duplicated.append(fid)
            rows[fid] = rec
        if duplicated:
            raise ContractError(f"{step}: duplicate file_id(s): {format_ids(sorted(set(duplicated)))}")
        unknown = sorted(set(rows) - known)
        if unknown:
            raise ContractError(
                f"{step}: {len(unknown)} record(s) for clips that are not in '{self.inputs[0]}' (was the labeler run "
                f"with another --input-step?): {format_ids(unknown)}"
            )
        fields = sorted({str(spec.source_field) for spec in self.dims if spec.producer == labeler_id})
        lacking = [fid for fid, rec in rows.items() if any(f not in rec for f in fields) or ERROR_FIELD not in rec]
        if lacking:
            raise ContractError(
                f"{step}: {len(lacking)} record(s) lack one of the fields {fields + [ERROR_FIELD]} that a label record "
                f"must carry: {format_ids(lacking)}"
            )
        return rows

    def _resolve(self, spec: DimensionSpec, clip: Mapping[str, Any], label_rows: Mapping[str, Mapping[str, Any]]) -> tuple[Any, str | None]:
        """``(raw value, None)`` or ``(None, reason the clip has no value for this dimension)``."""
        producer, field = str(spec.producer), str(spec.source_field)
        if producer == "inject":
            event_type = spec.params["event_type"]
            return [dict(ev) for ev in clip["events"] or [] if ev.get("type") == event_type], None
        if producer == "manifest":
            meta = clip["meta"] or {}
            if field not in meta:
                return None, f"manifest column '{field}' is absent"
            value = meta[field]
            return (None, f"manifest column '{field}' is empty") if is_missing(value) else (value, None)
        step = labeler_step_name(producer)
        rec = label_rows[producer].get(clip["file_id"])
        if rec is None:
            return None, f"no record in {step}"
        if rec[ERROR_FIELD] is not None:
            return None, f"{step} failed: {rec[ERROR_FIELD]}"
        value = rec[field]
        return (None, f"{step}.{field} is null") if is_missing(value) else (value, None)

    # -- records -------------------------------------------------------------------------

    def process(self, batch: list[dict]) -> list[dict]:
        outputs: list[dict] = []
        refused: list[str] = []
        unknown: list[str] = []
        for row in batch:
            clip, values = row["clip"], row["values"]
            out: dict[str, Any] = {
                "id": clip["clip_id"],
                "file_id": clip["file_id"],
                "corpus": clip["corpus"],
                "language": clip["language"],
                "split": clip["split"],
                "cell": clip["cell"],
                "audio_path": clip["degraded_path"],
                "duration": clip["duration"],
            }
            for spec in self.dims:
                try:
                    stored = kind_of(spec).store(values[spec.name], spec)
                except ContractError as exc:
                    refused.append(f"{clip['file_id']}: {exc}")
                    continue
                if str(spec.producer) == "inject":
                    # Events live once, under events[] (checked by the kind, validated against the label space here).
                    space = self.spaces.get(spec.name)
                    if space is not None:
                        field = spec.params["label_field"]
                        for ev in stored:
                            if space.canon(ev.get(field)) is None:
                                unknown.append(f"{clip['clip_id']}: {spec.name} label {ev.get(field)!r}")
                    continue
                out[spec.name] = stored
            out["events"] = [dict(ev) for ev in clip["events"] or []]
            outputs.append(out)
        if refused:
            raise ContractError(f"step '{self.step_name}': {len(refused)} value(s) were refused by their dimension kind: {format_ids(refused)}")
        if unknown:
            spaces = {name: sorted(space.labels()) for name, space in self.spaces.items()}
            raise ContractError(
                f"step '{self.step_name}': {len(unknown)} event label(s) are outside the label space of their dimension: "
                f"{format_ids(unknown)}. Label spaces in force: "
                + "; ".join(f"{name}: {format_ids(labels, 10)}" for name, labels in spaces.items())
                + ". A renamed distortion, a changed label table or a hand-written injector record does not match the "
                "closed vocabulary the evaluation scores against; fix the records or the declaration."
            )
        return outputs

    def finalize(self, records: list[dict]) -> None:
        if self._join is None:  # defensive: run() always reads the inputs first
            list(self.iter_inputs())
        assert self._join is not None
        join = self._join
        n_input = int(join["n_input"])
        dropped: dict[str, list[str]] = join["dropped"]
        dimensions = []
        for spec in self.dims:
            lacking: dict[str, str] = join["missing"][spec.name]
            allowed = spec.params.get("allow_missing") is True
            dimensions.append(
                {
                    "name": spec.name,
                    "kind": spec.kind,
                    "source": spec.source,
                    "allow_missing": allowed,
                    "n_missing": len(lacking),
                    "share_missing": len(lacking) / n_input if n_input else 0.0,
                    "action": "none" if not lacking else ("kept with a null value" if allowed else "dropped"),
                    "missing": dict(lacking),
                }
            )
        report = {
            "inputs": list(self.inputs),
            "dimensions_file": self.rundir.relativize(self.dimensions_path),
            "max_missing": self.max_missing,
            "n_input": n_input,
            "n_output": len(records),
            "n_dropped": len(dropped),
            "dropped": {fid: dropped[fid] for fid in sorted(dropped)},
            "dimensions": dimensions,
            "cells": dict(sorted(Counter(r["cell"] for r in records).items())),
            "corpora": dict(sorted(Counter(r["corpus"] for r in records).items())),
            "splits": dict(sorted(Counter(r["split"] for r in records).items())),
        }
        atomic_write_json(self.step_dir / REPORT_FILE, report)

        items: list[tuple[str, Any]] = [
            ("inputs", ", ".join(self.inputs)),
            ("dimensions", f"{len(self.dims)} stage-1 ({self.dimensions_path.name})"),
            ("records in / out", f"{n_input} / {len(records)}"),
            (f"dropped ({MAX_MISSING_KEY} = {self.max_missing:.2%})", f"{len(dropped)}" + (f": {format_ids(sorted(dropped))}" if dropped else "")),
            ("stale progress rows ignored", self.n_stale_ignored),
        ]
        for entry in dimensions:
            if entry["n_missing"]:
                items.append((f"missing {entry['name']}", f"{entry['n_missing']} ({entry['share_missing']:.2%}) -> {entry['action']}"))
        items.append(("cells", ", ".join(f"{k} {v}" for k, v in report["cells"].items())))
        items.append(("corpora", ", ".join(f"{k} {v}" for k, v in report["corpora"].items())))
        items.append(("report", str(self.step_dir / REPORT_FILE)))
        notes = [f"dropped {fid}: {'; '.join(dropped[fid])}" for fid in sorted(dropped)[:20]]
        if len(dropped) > 20:
            notes.append(f"... {len(dropped) - 20} more dropped clip(s), see the report")
        print(summary_block(self.step_name, items, notes), flush=True)
