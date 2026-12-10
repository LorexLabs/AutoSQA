"""``autosqa datagen inject verify``: did the injection rule hold? Seven gates over the ``inject`` records.

The gates look at the *noise events* of every corpus separately (a corpus with
short utterances behaves differently from one with long ones):

1. **dropped noise** -- clips whose planned noise was not applied (``dropped`` is
   not empty): at most ``max_dropped`` (count).
2. **span vs source** -- an event longer than its noise clip would mean the clip
   was repeated: none allowed (beyond ``tolerance_sec``).
3. **span vs speech** -- an event longer than the speech clip: none allowed.
4. **event fields** -- every event carries exactly the final schema (a missing or
   an unexpected key counts): none allowed.
5. **silence at the ends of the mixed slices** -- ``silence_sample`` random events
   (seed ``silence_seed``) are re-opened from ``src_path`` at ``src_start`` /
   ``src_dur``; the *median* share of leading, and of trailing, frames more than
   ``|silence_rel_db|`` dB under the slice's loudest frame must not exceed
   ``silence_max_median``; at most ``silence_max_unreadable`` slices may be
   unreadable or too short to measure.
6. **full coverage** -- events covering at least ``full_cover_ratio`` of their clip:
   less than ``full_cover_max_pct`` percent of the events.
7. **onset at zero** -- events starting within ``onset_sec``: less than
   ``onset_max_pct`` percent of the events.

Every threshold is a key under ``inject.verify`` in ``run.yaml``; the defaults
(:data:`DEFAULTS`) are the values the released data was checked against. The
result is written to ``<run>/reports/inject_verify.json`` and printed; the
command exits with status 1 when any gate fails. Whether the expert-model scores
are worse on noisy clips is checked by ``datagen label qc``, not here.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from autosqa.core.errors import ConfigError, ContractError
from autosqa.core.io import atomic_write_json
from autosqa.core.rundir import STATUS_COMPLETE, RunDir
from autosqa.datagen.distortion.inject import STEP_NAME
from autosqa.datagen.noise_prep.catalog import resolve_noise_path, source_roots
from autosqa.datagen.noise_prep.config import check_unknown_keys, format_ids

__all__ = [
    "DEFAULTS",
    "DISTORTION_KEYS",
    "NOISE_KEYS",
    "REPORT_NAME",
    "format_report",
    "slice_silence",
    "thresholds",
    "verify_inject",
]

REPORT_NAME = "inject_verify.json"

#: ``inject.verify`` keys and their defaults.
DEFAULTS: dict[str, float | int] = {
    "max_dropped": 0,
    "tolerance_sec": 1e-3,
    "full_cover_ratio": 0.98,
    "full_cover_max_pct": 2.0,
    "onset_sec": 0.05,
    "onset_max_pct": 3.0,
    "silence_rel_db": -40.0,
    "silence_sample": 400,
    "silence_seed": 0,
    "silence_max_median": 0.25,
    "silence_max_unreadable": 0,
}
_INT_KEYS = ("max_dropped", "silence_sample", "silence_seed", "silence_max_unreadable")

NOISE_KEYS = frozenset(
    {"type", "start", "end", "snr", "label", "category", "label_id", "source", "noise_clip_id", "src_path", "src_start", "src_dur"}
)
#: Noise keys that may be ``null`` (a flat label space has no categories or label ids).
_NULLABLE = frozenset({"category", "label_id"})
DISTORTION_KEYS = frozenset({"type", "start", "end", "label", "params"})

BANDS = ((0.0, 0.5, "<0.5s"), (0.5, 1.0, "0.5-1s"), (1.0, 3.0, "1-3s"), (3.0, 8.0, "3-8s"), (8.0, float("inf"), ">8s"))


def thresholds(run: RunDir) -> dict[str, float | int]:
    """:data:`DEFAULTS` overridden by ``inject.verify``; unknown keys and wrong types are :class:`ConfigError`."""
    section = run.config.section("inject.verify")
    check_unknown_keys(section, DEFAULTS, where="inject.verify")
    out = dict(DEFAULTS)
    for key, value in section.items():
        want_int = key in _INT_KEYS
        ok = not isinstance(value, bool) and isinstance(value, int if want_int else (int, float))
        if not ok:
            raise ConfigError(f"expected {'an integer' if want_int else 'a number'}, got {value!r}", path=f"inject.verify.{key}")
        out[key] = value
    return out


def _pct(values: list[float], q: float) -> float | None:
    """The ``q`` quantile by rank (``sorted[int(q * n)]``); ``None`` for no values (JSON has no NaN)."""
    xs = sorted(values)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def slice_silence(path: str | Path, start: float, dur: float, rel_db: float) -> tuple[float, float] | None:
    """``(leading, trailing)`` share of quiet 10 ms frames of the slice ``[start, start + dur)`` of ``path``.

    Read at the file's own sample rate, channels averaged. ``None`` when the
    slice is empty or shorter than three frames; ``(1.0, 1.0)`` for a slice of
    digital silence.
    """
    info = sf.info(str(path))
    x, sr = sf.read(
        str(path), start=int(start * info.samplerate), frames=int(dur * info.samplerate), dtype="float32", always_2d=True
    )
    if x.size == 0:
        return None
    mono = x.mean(axis=1)
    f = max(1, int(0.010 * sr))
    nf = len(mono) // f
    if nf < 3:
        return None
    if not np.any(mono):
        return 1.0, 1.0  # digital silence: relative to itself every frame would count as "the loudest"
    e = np.sqrt((mono[: nf * f].reshape(nf, f) ** 2).mean(axis=1) + 1e-12)
    loud = e >= (e.max() * (10 ** (rel_db / 20.0)))
    if not loud.any():
        return 1.0, 1.0
    idx = np.flatnonzero(loud)
    return float(idx[0] / nf), float((nf - 1 - idx[-1]) / nf)


def _event_problem(event: Any) -> str | None:
    if not isinstance(event, Mapping):
        return "not a mapping"
    kind = event.get("type")
    expected = NOISE_KEYS if kind == "Noise" else DISTORTION_KEYS if kind == "Distortion" else None
    if expected is None:
        return f"unknown type {kind!r}"
    missing = sorted(expected - set(event))
    extra = sorted(set(event) - expected)
    empty = sorted(k for k in expected - _NULLABLE if k in event and event[k] is None)
    if missing or extra or empty:
        return f"missing {missing}, unexpected {extra}, null {empty}"
    return None


def _gate(no: int, name: str, value: float | None, limit: float, ok: bool, unit: str = "") -> dict[str, Any]:
    return {"gate": no, "name": name, "value": value, "limit": limit, "unit": unit, "ok": bool(ok)}


def _verify_corpus(
    run: RunDir, code: str, records: list[dict], catalog: Mapping[str, Mapping], th: Mapping[str, Any], roots: Mapping[str, Path]
) -> dict:
    """The gates over one corpus; ``roots`` = ``{noise source name: root}`` for re-opening the noise slices."""
    tol = float(th["tolerance_sec"])
    spans: list[float] = []
    bands: Counter[str] = Counter()
    events: list[tuple[str, dict]] = []
    over_src: list[str] = []
    over_speech: list[str] = []
    bad_fields: list[str] = []
    dropped = [r["file_id"] for r in records if r.get("dropped")]
    full_cov = onset0 = 0
    for rec in records:
        dur = float(rec["duration"])
        for event in rec["events"]:
            problem = _event_problem(event)
            if problem is not None:
                bad_fields.append(f"{rec['file_id']}: {problem}")
                continue
            if event["type"] != "Noise":
                continue
            span = float(event["end"]) - float(event["start"])
            spans.append(span)
            bands[next(label for lo, hi, label in BANDS if lo <= span < hi)] += 1
            source = catalog.get(event["noise_clip_id"])
            if source is None:
                bad_fields.append(f"{rec['file_id']}: noise clip '{event['noise_clip_id']}' is not in the catalog")
            elif span > float(source["duration"]) + tol:
                over_src.append(rec["file_id"])
            if span > dur + tol:
                over_speech.append(rec["file_id"])
            if dur > 0 and span / dur >= float(th["full_cover_ratio"]):
                full_cov += 1
            if float(event["start"]) <= float(th["onset_sec"]):
                onset0 += 1
            events.append((rec["file_id"], event))

    n = len(spans)
    gates = [
        _gate(1, "clips whose planned noise was dropped", len(dropped), th["max_dropped"], len(dropped) <= th["max_dropped"]),
        _gate(2, "events longer than their noise clip (repetition)", len(over_src), 0, not over_src),
        _gate(3, "events longer than the speech clip", len(over_speech), 0, not over_speech),
        _gate(4, "events not in the final schema", len(bad_fields), 0, not bad_fields),
    ]

    rng = random.Random(int(th["silence_seed"]))
    sample = rng.sample(events, min(int(th["silence_sample"]), len(events)))
    lead: list[float] = []
    trail: list[float] = []
    unreadable: list[str] = []
    for fid, event in sample:
        try:
            measured = slice_silence(
                resolve_noise_path(roots, event["source"], event["src_path"], what=f"{fid}: noise event"),
                float(event["src_start"]),
                float(event["src_dur"]),
                float(th["silence_rel_db"]),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            unreadable.append(f"{fid}: {exc}")
            continue
        if measured is None:
            unreadable.append(f"{fid}: slice too short to measure")
            continue
        lead.append(measured[0])
        trail.append(measured[1])
    silence: dict[str, Any] = {"n_sampled": len(sample), "n_measured": len(lead), "unreadable": unreadable[:20]}
    if n == 0:
        gates.append(_gate(5, "median silence at either end of the mixed slices", 0.0, th["silence_max_median"], True, "share"))
    else:
        worst = max(_pct(lead, 0.5), _pct(trail, 0.5)) if lead else None  # None: no slice could be re-read -> fail
        ok = worst is not None and worst <= th["silence_max_median"] and len(unreadable) <= th["silence_max_unreadable"]
        silence.update(
            lead_p50=_pct(lead, 0.5), lead_p90=_pct(lead, 0.9), trail_p50=_pct(trail, 0.5), trail_p90=_pct(trail, 0.9)
        )
        gates.append(_gate(5, "median silence at either end of the mixed slices", worst, th["silence_max_median"], ok, "share"))
    share6 = 100.0 * full_cov / n if n else 0.0
    share7 = 100.0 * onset0 / n if n else 0.0
    gates.append(
        _gate(6, f"events covering >= {th['full_cover_ratio']:.0%} of the clip", share6, th["full_cover_max_pct"], share6 < th["full_cover_max_pct"] or n == 0, "%")
    )
    gates.append(
        _gate(7, f"events with onset <= {th['onset_sec']} s", share7, th["onset_max_pct"], share7 < th["onset_max_pct"] or n == 0, "%")
    )
    gates.sort(key=lambda g: g["gate"])
    return {
        "corpus": code,
        "n_clips": len(records),
        "n_noise_events": n,
        "span_sec": {"p05": _pct(spans, 0.05), "p50": _pct(spans, 0.50), "p95": _pct(spans, 0.95), "max": max(spans, default=0.0)},
        "span_bands_pct": {label: (100.0 * bands[label] / n if n else 0.0) for _, _, label in BANDS},
        "silence": silence,
        "offenders": {
            "dropped": dropped[:20],
            "over_source": over_src[:20],
            "over_speech": over_speech[:20],
            "bad_fields": bad_fields[:20],
        },
        "gates": gates,
        "ok": all(g["ok"] for g in gates),
    }


def verify_inject(run: RunDir) -> dict[str, Any]:
    """Run the gates on a complete, up-to-date ``inject`` step; write and return the report."""
    th = thresholds(run)
    state = run.read_state(STEP_NAME)
    if state is None or state.status != STATUS_COMPLETE:
        raise ContractError(f"step '{STEP_NAME}' is not complete in {run.path}; run 'autosqa datagen inject run' first")
    stale = run.stale_reasons(state)
    if stale:
        raise ContractError(f"step '{STEP_NAME}' is stale ({'; '.join(stale)}); re-run it before verifying")
    by_corpus: dict[str, list[dict]] = {}
    lacking: list[str] = []
    for index, rec in enumerate(run.iter_records(STEP_NAME)):
        need = ("file_id", "corpus", "duration", "events", "dropped")
        if any(k not in rec for k in need):
            lacking.append(str(rec.get("file_id", f"record #{index}")))
            continue
        by_corpus.setdefault(rec["corpus"], []).append(rec)
    if lacking:
        raise ContractError(f"{len(lacking)} inject record(s) lack one of the required fields: {format_ids(lacking)}")
    catalog: dict[str, dict] = {}
    if "noise.catalog" in [ref.step for ref in state.inputs]:
        catalog = {rec["clip_id"]: rec for rec in run.iter_records("noise.catalog")}
    roots = source_roots(run) if catalog else {}
    corpora = [_verify_corpus(run, code, records, catalog, th, roots) for code, records in by_corpus.items()]
    report = {"step": STEP_NAME, "ok": all(c["ok"] for c in corpora), "thresholds": th, "corpora": corpora}
    path = run.path / "reports" / REPORT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, report)
    report["report_path"] = str(path)
    return report


def format_report(report: Mapping[str, Any]) -> str:
    """The printed block of :func:`verify_inject`."""
    lines = [f"== {STEP_NAME} verify =="]
    for c in report["corpora"]:
        span = c["span_sec"]
        lines.append(f"  {c['corpus']}: {c['n_clips']} clips, {c['n_noise_events']} noise events")
        if c["n_noise_events"]:
            lines.append(f"      span  p05 {span['p05']:.2f}  p50 {span['p50']:.2f}  p95 {span['p95']:.2f}  max {span['max']:.2f} s")
            lines.append("      bands " + "  ".join(f"{k} {v:.1f}%" for k, v in c["span_bands_pct"].items()))
            s = c["silence"]
            if s["n_measured"]:
                lines.append(
                    f"      slices re-opened: {s['n_measured']} of {s['n_sampled']}; leading silence p50 {100 * s['lead_p50']:.1f}% "
                    f"p90 {100 * s['lead_p90']:.1f}%, trailing p50 {100 * s['trail_p50']:.1f}% p90 {100 * s['trail_p90']:.1f}%"
                )
            for problem in s["unreadable"]:
                lines.append(f"      unreadable slice: {problem}")
        for g in c["gates"]:
            value = "n/a" if g["value"] is None else f"{g['value']:.3f}" if isinstance(g["value"], float) else str(g["value"])
            lines.append(
                f"      gate {g['gate']} {g['name']:<52} {value:>8}{g['unit'] and ' ' + g['unit']}  "
                f"(limit {g['limit']})  {'OK' if g['ok'] else '<== FAIL'}"
            )
        for kind, ids in c["offenders"].items():
            if ids:
                lines.append(f"      {kind}: {format_ids(ids)}")
    lines.append(f"  report: {report.get('report_path', '-')}")
    lines.append("  all gates passed" if report["ok"] else "  FAILED: at least one gate did not pass")
    return "\n".join(lines)
