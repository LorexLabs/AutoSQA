"""``autosqa datagen label qc``: do the extracted labels look like they describe *this* audio?

A check, not a step. It reads ``steps/extract/records.jsonl`` (which must be
complete and not stale), looks at every stage-1 dimension of the run's
dimensions file, writes ``<run>/reports/label_qc.json``, prints a table and
fails (exit status 1 from the command line) when any gate fails. The gates
exist because a labeling job can finish "successfully" with scores that belong
to other audio (a stale cache, a wrong path): nothing is null, everything
parses, and the dataset is wrong. Two things give that away: a degenerate
distribution, and noisy clips that do not score worse than clean ones.

Scalar dimensions (kind ``scalar`` or a subclass)
    ``too_few``       fewer than ``min_values`` numeric values
    ``out_of_range``  share of values outside ``params.range`` above ``max_out_of_range``
    ``flat``          standard deviation below ``flat_sd_frac`` x the width of the range
    ``spiked``        the most frequent value (rounded to ``top_value_decimals``) holds
                      more than ``max_top_value_share`` of the clips
    ``pinned``        more than ``max_pinned_share`` of the values sit at or beyond an
                      end of the range
    ``not_lower``     only for a dimension that declares ``qc: {expect_lower_when: <event
                      type(s)>}``: mean over the clips WITHOUT such an event minus mean over
                      the clips WITH one must exceed ``min_gap_frac`` x the width of the
                      range (0: strictly lower). An empty group fails: there is nothing
                      to compare.
Categorical dimensions
    label counts; a value outside ``params.labels`` fails (``unknown_labels``), and
    ``missing`` as above.
Event dimensions
    informational only: clips with an event, events, distinct labels.

Thresholds
    The top-level ``qc:`` section of ``run.yaml``; every key is optional and
    defaults to :data:`DEFAULTS` (thresholds
    scaled to the width of the range so that they apply to any scale: a standard
    deviation of 0.15 on a 1-5 scale is ``flat_sd_frac: 0.0375``). A dimension
    may override the fraction thresholds for itself in its own ``qc:`` block
    (``qc: {expect_lower_when: Noise, max_pinned_share: 0.5}``).
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autosqa.core.config import ConfigError
from autosqa.core.errors import ContractError
from autosqa.core.hashing import sha256_file
from autosqa.core.io import atomic_write_json
from autosqa.core.rundir import STATUS_COMPLETE, RunDir
from autosqa.datagen.labeling.base import format_ids
from autosqa.datagen.labeling.extract import EXTRACT_STEP
from autosqa.dimensions import (
    CategoricalKind,
    DimensionSpec,
    EventKind,
    ScalarKind,
    is_missing,
    kind_of,
    load_dimensions,
)
from autosqa.dimensions.spec import QC_THRESHOLD_KEYS

__all__ = ["DEFAULTS", "REPORT_NAME", "QcReport", "check_records", "qc_thresholds", "run_qc"]

REPORT_NAME = "label_qc.json"
#: Package defaults of the top-level ``qc:`` section.
DEFAULTS: dict[str, float | int] = {
    "min_values": 100,  # a scalar dimension with fewer numeric values cannot be judged
    "max_out_of_range": 0.0,  # share of values outside params.range
    "flat_sd_frac": 0.0375,  # sd 0.15 on a 1-5 scale
    "max_top_value_share": 0.30,  # share of the single most frequent value
    "top_value_decimals": 2,  # rounding applied before counting the most frequent value
    "max_pinned_share": 0.30,  # share of values at or beyond an end of the range
    "min_gap_frac": 0.0,  # expect_lower_when: required gap, as a fraction of the range width
}
_INT_KEYS = frozenset({"min_values", "top_value_decimals"})
assert QC_THRESHOLD_KEYS == set(DEFAULTS) - _INT_KEYS, "dimensions.spec.QC_THRESHOLD_KEYS and qc.DEFAULTS disagree"


@dataclass
class QcReport:
    """Result of :func:`run_qc` / :func:`check_records`: the JSON payload, the failed gates and the table."""

    data: dict[str, Any]
    failures: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    path: Path | None = None

    @property
    def ok(self) -> bool:
        return not self.failures

    def render(self) -> str:
        out = list(self.lines)
        if self.failures:
            out.append(f"FAILED GATES ({len(self.failures)}):")
            out.extend(f"  - {f}" for f in self.failures)
            out.append("The labels look cached or degenerate: do NOT build the dataset from them before this is understood.")
        else:
            out.append("OK: every gate passed")
        return "\n".join(out)


# -- configuration -----------------------------------------------------------------------------


def qc_thresholds(section: Any, *, source: str | None = None) -> dict[str, float | int]:
    """The ``qc:`` section merged over :data:`DEFAULTS`; unknown keys and bad values are :class:`ConfigError`."""
    if section is None:
        section = {}
    if not isinstance(section, Mapping):
        raise ConfigError(f"expected a mapping of thresholds, got {type(section).__name__}", path="qc", source=source)
    unknown = sorted(set(section) - set(DEFAULTS))
    if unknown:
        raise ConfigError(f"unknown key(s) {unknown}; allowed: {sorted(DEFAULTS)}", path="qc", source=source)
    out = dict(DEFAULTS)
    for key, value in section.items():
        if key in _INT_KEYS:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigError(f"must be a non-negative integer, got {value!r}", path=f"qc.{key}", source=source)
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise ConfigError(f"must be a fraction in [0, 1], got {value!r}", path=f"qc.{key}", source=source)
        out[key] = value
    return out


def _event_types(spec: DimensionSpec) -> list[str] | None:
    when = spec.qc.get("expect_lower_when")
    if when is None:
        return None
    return [when] if isinstance(when, str) else list(when)


# -- per-kind checks -----------------------------------------------------------------------------


def _gate(gates: dict[str, dict[str, Any]], name: str, ok: bool, detail: str) -> None:
    gates[name] = {"ok": bool(ok), "detail": detail}


def _check_scalar(spec: DimensionSpec, records: Sequence[Mapping[str, Any]], thresholds: Mapping[str, Any]) -> dict[str, Any]:
    kind = kind_of(spec)
    th = {**thresholds, **{k: v for k, v in spec.qc.items() if k in QC_THRESHOLD_KEYS}}
    lo, hi = (float(x) for x in spec.params["range"])
    width = hi - lo
    n = len(records)
    values: list[float] = []
    flags: list[bool | None] = []  # per numeric value: does the clip carry an expect_lower_when event?
    types = _event_types(spec)
    not_numbers: list[str] = []
    n_missing = 0
    for rec in records:
        value = kind.value_of(rec, spec)
        if is_missing(value):
            n_missing += 1
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            not_numbers.append(f"{rec.get('id')}={value!r}")
            continue
        values.append(float(value))
        flags.append(None if types is None else any(ev.get("type") in types for ev in rec.get("events") or []))
    if not_numbers:
        raise ContractError(f"dimension '{spec.name}': {len(not_numbers)} record(s) hold a value that is not a finite number: {format_ids(not_numbers)}")

    gates: dict[str, dict[str, Any]] = {}
    stats: dict[str, Any] = {"kind": "scalar", "source": spec.source, "range": [lo, hi], "n": len(values), "n_missing": n_missing}
    share_missing = n_missing / n if n else 0.0
    stats["share_missing"] = share_missing
    if spec.params.get("allow_missing") is True:
        stats["missing_allowed"] = True
    # No `missing` gate: `label extract` already dropped (within data.max_missing) or refused such clips; n_missing
    # is reported for a dimension that allows missing values.
    enough = len(values) >= max(int(th["min_values"]), 1)
    _gate(gates, "too_few", enough, f"{len(values)} numeric value(s); min_values {th['min_values']}")
    if values:
        sd = statistics.pstdev(values)
        top, n_top = Counter(round(v, int(th["top_value_decimals"])) for v in values).most_common(1)[0]
        n_out = sum(1 for v in values if v < lo or v > hi)
        n_pinned = sum(1 for v in values if v <= lo or v >= hi)
        stats.update(
            min=min(values), max=max(values), mean=statistics.fmean(values), sd=sd, top_value=top, top_value_share=n_top / len(values),
            n_out_of_range=n_out, share_out_of_range=n_out / len(values), share_pinned=n_pinned / len(values),
        )  # fmt: skip
        _gate(gates, "out_of_range", n_out / len(values) <= th["max_out_of_range"],
              f"{n_out} value(s) ({n_out / len(values):.2%}) outside [{lo:g}, {hi:g}] (min {min(values):g}, max {max(values):g}); max_out_of_range {th['max_out_of_range']:.2%}")  # fmt: skip
        if enough:
            _gate(gates, "flat", sd >= th["flat_sd_frac"] * width, f"sd {sd:.4f}; FLAT below flat_sd_frac {th['flat_sd_frac']:g} x width {width:g} = {th['flat_sd_frac'] * width:.4f}")
            _gate(gates, "spiked", n_top / len(values) <= th["max_top_value_share"],
                  f"{n_top / len(values):.1%} of the clips read {top:g}; max_top_value_share {th['max_top_value_share']:.0%}")  # fmt: skip
            _gate(gates, "pinned", n_pinned / len(values) <= th["max_pinned_share"],
                  f"{n_pinned / len(values):.1%} of the values sit at or beyond an end of [{lo:g}, {hi:g}]; max_pinned_share {th['max_pinned_share']:.0%}")  # fmt: skip
    if types is not None:
        with_event = [v for v, flag in zip(values, flags, strict=True) if flag]
        without = [v for v, flag in zip(values, flags, strict=True) if not flag]
        label = "/".join(types)
        stats["expect_lower_when"] = types
        stats["n_with_event"], stats["n_without_event"] = len(with_event), len(without)
        if not with_event or not without:
            _gate(gates, "not_lower", False, f"nothing to compare: {len(with_event)} clip(s) with a {label} event, {len(without)} without")
        else:
            gap = statistics.fmean(without) - statistics.fmean(with_event)
            stats["mean_with_event"], stats["mean_without_event"], stats["gap"] = statistics.fmean(with_event), statistics.fmean(without), gap
            need = th["min_gap_frac"] * width
            _gate(gates, "not_lower", gap > need,
                  f"mean without a {label} event {statistics.fmean(without):.3f}, with one {statistics.fmean(with_event):.3f}: gap {gap:+.3f}, must exceed {need:g} (min_gap_frac {th['min_gap_frac']:g})")  # fmt: skip
    stats["thresholds"] = {k: th[k] for k in sorted(DEFAULTS)}
    stats["gates"] = gates
    return stats


def _check_categorical(spec: DimensionSpec, records: Sequence[Mapping[str, Any]], thresholds: Mapping[str, Any]) -> dict[str, Any]:
    kind = kind_of(spec)
    labels = list(spec.params["labels"])
    counts: Counter[str] = Counter()
    unknown: dict[str, list[str]] = {}
    n_missing = 0
    for rec in records:
        value = kind.value_of(rec, spec)
        if is_missing(value):
            n_missing += 1
        elif value in labels:
            counts[value] += 1
        else:
            unknown.setdefault(repr(value), []).append(str(rec.get("id")))
    n = len(records)
    share_missing = n_missing / n if n else 0.0
    gates: dict[str, dict[str, Any]] = {}
    detail = "; ".join(f"{value} on {len(ids)} clip(s): {format_ids(ids)}" for value, ids in unknown.items())
    _gate(gates, "unknown_labels", not unknown, f"values outside the labels {labels}: {detail}" if unknown else "every value is a declared label")
    return {
        "kind": "categorical", "source": spec.source, "labels": labels, "n": sum(counts.values()), "n_missing": n_missing,
        "share_missing": share_missing, "missing_allowed": spec.params.get("allow_missing") is True,
        "counts": {label: counts.get(label, 0) for label in labels}, "unknown": {k: len(v) for k, v in unknown.items()}, "gates": gates,
    }  # fmt: skip


def _check_event(spec: DimensionSpec, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    kind = kind_of(spec)
    label_field = spec.params["label_field"]
    n_clips = n_events = 0
    labels: Counter[str] = Counter()
    for rec in records:
        events = kind.value_of(rec, spec)
        n_clips += bool(events)
        n_events += len(events)
        labels.update(str(ev.get(label_field)) for ev in events)
    return {"kind": "event", "source": spec.source, "event_type": spec.params["event_type"], "n_clips_with_event": n_clips,
            "n_events": n_events, "n_labels": len(labels), "gates": {}}  # fmt: skip


# -- the check -----------------------------------------------------------------------------------


def check_records(records: Sequence[Mapping[str, Any]], dims: Sequence[DimensionSpec], thresholds: Mapping[str, Any], *, title: str = "label qc") -> QcReport:
    """Run every gate over ``records`` (extract records) for the stage-1 ``dims``; pure function, no I/O."""
    if not records:
        raise ContractError("label qc: there are no records to check")
    for spec in dims:
        if spec.qc.get("expect_lower_when") is not None and not isinstance(kind_of(spec), ScalarKind):
            raise ConfigError(f"dimension '{spec.name}': qc.expect_lower_when applies to scalar dimensions only (this one is '{spec.kind}')", path="qc.expect_lower_when")
    cells = dict(sorted(Counter(str(r.get("cell")) for r in records).items()))
    data: dict[str, Any] = {"n_records": len(records), "cells": cells, "thresholds": dict(thresholds), "dimensions": {}}
    lines = [f"== {title} ==", f"  records {len(records)} | " + ", ".join(f"{k} {v}" for k, v in cells.items())]
    failures: list[str] = []
    scalar_rows: list[list[str]] = []
    other_lines: list[str] = []
    for spec in dims:
        if spec.stage != 1:
            continue
        kind = kind_of(spec)
        if isinstance(kind, ScalarKind):
            stats = _check_scalar(spec, records, thresholds)
            scalar_rows.append(_scalar_row(spec.name, stats))
        elif isinstance(kind, CategoricalKind):
            stats = _check_categorical(spec, records, thresholds)
            counts = ", ".join(f"{k} {v}" for k, v in stats["counts"].items())
            other_lines.append(f"  {spec.name} (categorical): {counts}; missing {stats['n_missing']}{' (allowed)' if stats['missing_allowed'] else ''}  {_verdict(stats)}")
        elif isinstance(kind, EventKind):
            stats = _check_event(spec, records)
            other_lines.append(f"  {spec.name} (event {stats['event_type']}): {stats['n_clips_with_event']} clip(s) with an event, {stats['n_events']} event(s), {stats['n_labels']} distinct label(s)")
        else:
            stats = {"kind": spec.kind, "source": spec.source, "gates": {}, "note": "no checks for this kind"}
            other_lines.append(f"  {spec.name} ({spec.kind}): not checked (no checks for this kind)")
        data["dimensions"][spec.name] = stats
        failures.extend(f"{spec.name}: {gate} -- {g['detail']}" for gate, g in stats["gates"].items() if not g["ok"])
    if scalar_rows:
        header = ["dimension", "n", "missing", "min", "max", "mean", "sd", "top value (share)", "pinned", "out of range", "lower when: gap", "verdict"]
        widths = [max(len(row[i]) for row in [header, *scalar_rows]) for i in range(len(header))]
        lines.extend("  " + "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip() for row in [header, *scalar_rows])
    lines.extend(other_lines)
    data["failures"] = failures
    data["ok"] = not failures
    return QcReport(data=data, failures=failures, lines=lines)


def _verdict(stats: Mapping[str, Any]) -> str:
    failed = [name for name, g in stats["gates"].items() if not g["ok"]]
    return "<== " + ", ".join(failed).upper() if failed else "ok"


def _scalar_row(name: str, s: Mapping[str, Any]) -> list[str]:
    if "mean" not in s:
        return [name, str(s["n"]), str(s["n_missing"]), "-", "-", "-", "-", "-", "-", "-", "-", _verdict(s)]
    gap = "-"
    if "expect_lower_when" in s:
        gap = "/".join(s["expect_lower_when"]) + (f": {s['gap']:+.3f}" if "gap" in s else ": n/a")
    return [
        name, str(s["n"]), str(s["n_missing"]), f"{s['min']:.2f}", f"{s['max']:.2f}", f"{s['mean']:.2f}", f"{s['sd']:.3f}",
        f"{s['top_value']:g} ({s['top_value_share']:.1%})", f"{s['share_pinned']:.1%}", str(s["n_out_of_range"]), gap, _verdict(s),
    ]  # fmt: skip


def run_qc(run: RunDir) -> QcReport:
    """Check ``steps/extract`` of ``run`` and write ``reports/label_qc.json``; see the module docstring."""
    from autosqa.datagen.corpus.config import resolve_run_path

    source = str(run.run_yaml)
    thresholds = qc_thresholds(run.config.get("qc"), source=source)
    state = run.read_state(EXTRACT_STEP)
    command = f"autosqa datagen label extract --run {run.path}"
    if state is None:
        raise ContractError(f"label qc reads step '{EXTRACT_STEP}', which has not been run. Run: {command}")
    if state.status != STATUS_COMPLETE:
        raise ContractError(f"label qc reads step '{EXTRACT_STEP}', whose status is '{state.status}', not complete. Run: {command}")
    reasons = run.stale_reasons(state)
    if reasons:
        raise ContractError(f"label qc: step '{EXTRACT_STEP}' is stale ({'; '.join(reasons)}). Run: {command} --fresh")
    if sha256_file(run.records_path(EXTRACT_STEP)) != state.records_sha256:
        raise ContractError(f"label qc: steps/{EXTRACT_STEP}/records.jsonl changed on disk since the step completed. Run: {command}")
    dims = [d for d in load_dimensions(resolve_run_path(run, run.config.require("dimensions", str), key="dimensions")) if d.stage == 1]
    records = list(run.iter_records(EXTRACT_STEP))
    report = check_records(records, dims, thresholds, title=f"label qc: {run.path.name}")
    report.data = {"run": run.path.name, "step": EXTRACT_STEP, "records_sha256": state.records_sha256, **report.data}
    report.path = run.path / "reports" / REPORT_NAME
    atomic_write_json(report.path, report.data)
    return report
