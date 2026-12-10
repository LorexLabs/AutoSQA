"""Dataset statistics: one pass over the final records, driven by the dimensions file.

:func:`compute_stats` reads the records of ``dataset`` (or ``extract``, for a
run without descriptions), joins the ``inject`` records for the manifest
metadata (``meta.speaker``) and returns a JSON-serialisable dictionary:

* ``totals``: clips, hours, clip duration distribution and histogram (1 s bins);
* ``by``: clips and hours per ``corpus``, ``language``, ``split`` and ``cell``, and
  the cross tables corpus x split and language x cell;
* ``dimensions``: one entry per declared dimension, by kind --

  - scalar: distribution, a 20-bin histogram over ``params.range``, the mean per
    cell and per language;
  - categorical: value counts overall and per corpus and per language (the
    gender balance, when a gender dimension is declared);
  - event: events and clips with at least one, events per clip, label counts
    (the ``top`` most frequent and the long tail summed up), counts of the
    ``category`` and ``source`` fields when the events carry them, event
    duration and (when present) SNR distributions and histograms, events per split,
    and per language by ``category`` (or by label when the events carry none);
  - text: word-count distribution and histogram, per language;

* ``correlations``: Pearson correlation between the scalar dimensions;
* ``event_cooccurrence``: for each pair of event dimensions, the clips holding both,
  by the ``category`` (or label) of the first event of each;
* ``speakers``: per corpus, the number of speakers, clips per speaker, the
  share of the ten largest speakers and the Gini coefficient of clips over
  speakers (from ``meta.speaker``; a corpus whose manifest has no speaker
  column is listed under ``no_speaker`` instead);
* ``noise_pool``: clips per noise split when the ``noise.split`` step exists.

:func:`render_markdown` turns it into ``dataset_stats.md``. Nothing here needs
an optional package; the figures are :mod:`autosqa.datagen.report.figures`.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from autosqa.core.errors import ContractError, StaleUpstreamError
from autosqa.core.rundir import STATUS_COMPLETE, RunDir
from autosqa.datagen.describe.config import format_ids, run_dimensions
from autosqa.dimensions import DimensionSpec, kind_of
from autosqa.dimensions.kinds import CategoricalKind, EventKind, ScalarKind, TextKind

__all__ = ["GROUP_FIELDS", "compute_stats", "distribution", "gini", "histogram", "load_report_records", "render_markdown"]

#: Record fields the clips are grouped by.
GROUP_FIELDS = ("corpus", "language", "split", "cell")
SPLIT_ORDER = ("train", "val", "test")
CELL_ORDER = ("clean", "noise_only", "distortion_only", "noise_and_distortion")


# -- small numeric helpers -------------------------------------------------------------------------


def distribution(values: Iterable[float]) -> dict[str, float] | None:
    """``n, mean, std, min, p05, p25, median, p75, p95, max`` of ``values`` (``None`` when empty)."""
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size == 0:
        return None
    q = np.percentile(arr, [5, 25, 50, 75, 95])
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p05": float(q[0]),
        "p25": float(q[1]),
        "median": float(q[2]),
        "p75": float(q[3]),
        "p95": float(q[4]),
        "max": float(arr.max()),
    }


def histogram(values: Sequence[float], *, lo: float, hi: float, bins: int) -> dict[str, list[float]]:
    """``{"edges": [...], "counts": [...]}`` over ``[lo, hi]`` (values outside are clipped into the end bins)."""
    if not hi > lo:
        hi = lo + 1.0
    arr = np.clip(np.asarray(values, dtype=np.float64), lo, hi)
    counts, edges = np.histogram(arr, bins=bins, range=(lo, hi))
    return {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts]}


def unit_histogram(values: Sequence[float], *, width: float) -> dict[str, list[float]] | None:
    """A histogram with bins of ``width`` from ``floor(min)`` to ``ceil(max)``."""
    if not values:
        return None
    lo = math.floor(min(values) / width) * width
    hi = math.ceil(max(values) / width) * width
    bins = max(1, int(round((hi - lo) / width)))
    return histogram(values, lo=lo, hi=lo + bins * width, bins=bins)


def gini(counts: Sequence[int]) -> float:
    """Gini coefficient of a list of non-negative counts (0: all equal; towards 1: one holds everything)."""
    arr = np.sort(np.asarray(counts, dtype=np.float64))
    if arr.size == 0 or arr.sum() == 0:
        return 0.0
    n = arr.size
    cum = np.cumsum(arr)
    return float((n + 1 - 2 * (cum.sum() / cum[-1])) / n)


def _ordered(counter: Mapping[str, Any], order: Sequence[str] = ()) -> dict[str, Any]:
    keys = [k for k in order if k in counter] + sorted(k for k in counter if k not in order)
    return {k: counter[k] for k in keys}


# -- input ----------------------------------------------------------------------------------------


def load_report_records(run: RunDir, source_step: str) -> tuple[list[dict], dict[str, dict]]:
    """The records of ``source_step`` and the ``inject`` record of each clip (``{clip id: record}``).

    Both steps must be built, complete and up to date (not STALE: the
    numbers would describe records the configuration no longer produces);
    every clip must have its ``inject`` record.
    """
    for step in (source_step, "inject"):
        why = run.unusable_reason(step)
        if why is not None:
            raise StaleUpstreamError(
                "datagen report",
                step,
                f"{why}. The report describes the records the configuration produces; re-run the step "
                f"(`autosqa run status {run.path}` lists what to re-run) and report again",
            )
    records = [{k: v for k, v in rec.items() if not k.startswith("_")} for rec in run.iter_records(source_step)]
    inject = {rec["clip_id"]: rec for rec in run.iter_records("inject")}
    missing = [rec.get("id", "?") for rec in records if rec.get("id") not in inject]
    if missing:
        raise ContractError(f"{len(missing)} '{source_step}' record(s) have no 'inject' record: {format_ids(missing)}")
    return records, inject


# -- the statistics -------------------------------------------------------------------------------


def compute_stats(run: RunDir, *, source_step: str = "dataset", top: int = 20) -> dict[str, Any]:
    """Statistics of the clips of ``source_step`` (see the module docstring)."""
    records, inject = load_report_records(run, source_step)
    dims = run_dimensions(run)
    lacking = [f"{rec.get('id', '?')} ({f})" for rec in records for f in ("id", "duration", *GROUP_FIELDS) if f not in rec]
    if lacking:
        raise ContractError(f"{len(lacking)} '{source_step}' record field(s) missing: {format_ids(lacking)}")
    durations = [float(rec["duration"]) for rec in records]
    stats: dict[str, Any] = {
        "source_step": source_step,
        "totals": {
            "clips": len(records),
            "hours": sum(durations) / 3600.0,
            "duration": distribution(durations),
            "duration_histogram": unit_histogram(durations, width=1.0),
        },
        "by": {field: _group(records, field) for field in GROUP_FIELDS},
        "cross": {
            "corpus_split": _cross(records, "corpus", "split", SPLIT_ORDER),
            "language_cell": _cross(records, "language", "cell", CELL_ORDER),
        },
        "dimensions": {},
    }
    for spec in dims:
        if not any(spec.name in rec for rec in records) and not isinstance(kind_of(spec), EventKind):
            continue  # e.g. the text dimension on extract records
        stats["dimensions"][spec.name] = _dimension(records, spec, top)
    scalars = [spec.name for spec in dims if isinstance(kind_of(spec), ScalarKind) and spec.name in stats["dimensions"]]
    stats["correlations"] = _correlations(records, scalars)
    stats["event_cooccurrence"] = _cooccurrence(records, dims)
    stats["speakers"], stats["no_speaker"] = _speakers(records, inject)
    stats["noise_pool"] = _noise_pool(run)
    return stats


def _group(records: Sequence[Mapping[str, Any]], field: str) -> dict[str, dict[str, float]]:
    clips: Counter[str] = Counter()
    seconds: Counter[str] = Counter()
    for rec in records:
        clips[rec[field]] += 1
        seconds[rec[field]] += float(rec["duration"])
    order = SPLIT_ORDER if field == "split" else CELL_ORDER if field == "cell" else ()
    total = len(records) or 1
    return _ordered({k: {"clips": clips[k], "share": clips[k] / total, "hours": seconds[k] / 3600.0} for k in clips}, order)


def _cross(records: Sequence[Mapping[str, Any]], row: str, col: str, order: Sequence[str]) -> dict[str, dict[str, int]]:
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in records:
        table[rec[row]][rec[col]] += 1
    return {r: _ordered(dict(table[r]), order) for r in sorted(table)}


def _dimension(records: Sequence[Mapping[str, Any]], spec: DimensionSpec, top: int) -> dict[str, Any]:
    kind = kind_of(spec)
    if isinstance(kind, ScalarKind):
        lo, hi = (float(x) for x in spec.params["range"])
        values = [(rec, float(rec[spec.name])) for rec in records if rec.get(spec.name) is not None]
        by_cell: dict[str, list[float]] = defaultdict(list)
        by_lang: dict[str, list[float]] = defaultdict(list)
        for rec, v in values:
            by_cell[rec["cell"]].append(v)
            by_lang[rec["language"]].append(v)
        return {
            "kind": "scalar",
            "range": [lo, hi],
            "missing": len(records) - len(values),
            "stats": distribution(v for _, v in values),
            "histogram": histogram([v for _, v in values], lo=lo, hi=hi, bins=20),
            "mean_by_cell": _ordered({c: float(np.mean(v)) for c, v in by_cell.items()}, CELL_ORDER),
            "mean_by_language": {k: float(np.mean(v)) for k, v in sorted(by_lang.items())},
        }
    if isinstance(kind, CategoricalKind):
        overall: Counter[str] = Counter()
        per: dict[str, dict[str, Counter[str]]] = {"corpus": defaultdict(Counter), "language": defaultdict(Counter)}
        for rec in records:
            value = rec.get(spec.name)
            label = "(missing)" if value is None else str(value)
            overall[label] += 1
            for field, table in per.items():
                table[rec[field]][label] += 1
        return {
            "kind": "categorical",
            "counts": dict(overall.most_common()),
            "shares": {k: v / (len(records) or 1) for k, v in overall.most_common()},
            "by_corpus": {k: dict(v.most_common()) for k, v in sorted(per["corpus"].items())},
            "by_language": {k: dict(v.most_common()) for k, v in sorted(per["language"].items())},
        }
    if isinstance(kind, EventKind):
        return _events(records, spec, kind, top)
    if isinstance(kind, TextKind):
        words = [len(str(rec[spec.name]).split()) for rec in records if rec.get(spec.name)]
        by_lang: dict[str, list[int]] = defaultdict(list)
        for rec in records:
            if rec.get(spec.name):
                by_lang[rec["language"]].append(len(str(rec[spec.name]).split()))
        return {
            "kind": "text",
            "missing": len(records) - len(words),
            "words": distribution(words),
            "words_histogram": unit_histogram(words, width=10.0),
            "words_by_language": {k: distribution(v) for k, v in sorted(by_lang.items())},
        }
    return {"kind": spec.kind, "note": "no statistics for this kind"}


def _events(records: Sequence[Mapping[str, Any]], spec: DimensionSpec, kind: EventKind, top: int) -> dict[str, Any]:
    label_field = spec.params["label_field"]
    labels: Counter[str] = Counter()
    fields: dict[str, Counter[str]] = {"category": Counter(), "source": Counter()}
    per_clip: Counter[int] = Counter()
    by_split: Counter[str] = Counter()
    by_language: dict[str, Counter[str]] = defaultdict(Counter)
    group_field = event_group_field(records, spec, kind)
    seconds: list[float] = []
    snr: list[float] = []
    for rec in records:
        events = kind.select_events(rec, spec)
        per_clip[len(events)] += 1
        for ev in events:
            labels[str(ev.get(label_field))] += 1
            by_split[rec["split"]] += 1
            by_language[rec["language"]][str(ev.get(group_field))] += 1
            for field, counter in fields.items():
                if ev.get(field) is not None:
                    counter[str(ev[field])] += 1
            seconds.append(float(ev["end"]) - float(ev["start"]))
            if isinstance(ev.get("snr"), (int, float)):
                snr.append(float(ev["snr"]))
    ranked = labels.most_common()
    head, tail = ranked[:top], ranked[top:]
    out: dict[str, Any] = {
        "kind": "event",
        "event_type": kind.event_type(spec),
        "events": sum(labels.values()),
        "clips_with": sum(n for k, n in per_clip.items() if k > 0),
        "events_per_clip": {str(k): per_clip[k] for k in sorted(per_clip)},
        "events_by_split": _ordered(dict(by_split), SPLIT_ORDER),
        "group_field": group_field,
        "by_language": {k: dict(v.most_common()) for k, v in sorted(by_language.items())},
        "n_labels": len(labels),
        "labels_top": [[label, n] for label, n in head],
        "labels_tail": {"labels": len(tail), "events": sum(n for _, n in tail), "min_events": min((n for _, n in ranked), default=0)},
        "event_seconds": distribution(seconds),
        "event_seconds_histogram": unit_histogram(seconds, width=0.5),
    }
    for field, counter in fields.items():
        if counter:
            out[f"{field}_counts"] = dict(counter.most_common())
    if snr:
        out["snr"] = distribution(snr)
        out["snr_histogram"] = unit_histogram(snr, width=1.0)
    return out


def event_group_field(records: Sequence[Mapping[str, Any]], spec: DimensionSpec, kind: EventKind) -> str:
    """``category`` when every event of the dimension carries one (a coarse grouping), else the label field."""
    events = [ev for rec in records for ev in kind.select_events(rec, spec)]
    if events and all(ev.get("category") is not None for ev in events):
        return "category"
    return spec.params["label_field"]


def _cooccurrence(records: Sequence[Mapping[str, Any]], dims: Sequence[DimensionSpec]) -> list[dict[str, Any]]:
    """For every pair of event dimensions: clips per (group of the first event of A, group of the first event of B)."""
    events = [spec for spec in dims if isinstance(kind_of(spec), EventKind)]
    out = []
    for i, a in enumerate(events):
        for b in events[i + 1 :]:
            ka, kb = kind_of(a), kind_of(b)
            fa, fb = event_group_field(records, a, ka), event_group_field(records, b, kb)
            table: dict[str, Counter[str]] = defaultdict(Counter)
            for rec in records:
                ea, eb = ka.select_events(rec, a), kb.select_events(rec, b)
                if ea and eb:
                    table[str(ea[0].get(fa))][str(eb[0].get(fb))] += 1
            out.append({"rows": a.name, "row_field": fa, "cols": b.name, "col_field": fb,
                        "table": {r: dict(sorted(c.items())) for r, c in sorted(table.items())}})  # fmt: skip
    return out


def _correlations(records: Sequence[Mapping[str, Any]], names: Sequence[str]) -> dict[str, Any]:
    rows = [[float(rec[n]) for n in names] for rec in records if all(rec.get(n) is not None for n in names)]
    if len(names) < 2 or len(rows) < 3:
        return {"dimensions": list(names), "matrix": None}
    arr = np.asarray(rows, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        matrix = np.corrcoef(arr, rowvar=False)
    return {"dimensions": list(names), "matrix": [[None if math.isnan(x) else float(x) for x in row] for row in matrix]}


def _speakers(records: Sequence[Mapping[str, Any]], inject: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    per: dict[str, Counter[str]] = defaultdict(Counter)
    seconds: dict[str, Counter[str]] = defaultdict(Counter)
    unknown: Counter[str] = Counter()
    for rec in records:
        speaker = (inject[rec["id"]].get("meta") or {}).get("speaker")
        if speaker is None:
            unknown[rec["corpus"]] += 1
            continue
        per[rec["corpus"]][str(speaker)] += 1
        seconds[rec["corpus"]][str(speaker)] += float(rec["duration"])
    out: dict[str, Any] = {}
    for corpus in sorted(per):
        counts = sorted(per[corpus].values(), reverse=True)
        total = sum(counts)
        out[corpus] = {
            "speakers": len(counts),
            "clips_without_speaker": unknown.get(corpus, 0),
            "clips_per_speaker": distribution(counts),
            "top10_share": sum(counts[:10]) / total,
            "gini": gini(counts),
            "max_hours_one_speaker": max(seconds[corpus].values()) / 3600.0,
            "lorenz": _lorenz(counts),
        }
    no_speaker = sorted(c for c in unknown if c not in per)
    return out, no_speaker


def _lorenz(counts: Sequence[int], points: int = 50) -> list[list[float]]:
    """Up to ``points`` (share of speakers, share of clips) pairs, speakers in ascending order of clips."""
    arr = np.sort(np.asarray(counts, dtype=np.float64))
    cum = np.concatenate([[0.0], np.cumsum(arr) / arr.sum()])
    xs = np.linspace(0, arr.size, min(points, arr.size) + 1).round().astype(int)
    return [[float(x / arr.size), float(cum[x])] for x in xs]


def _noise_pool(run: RunDir) -> dict[str, Any] | None:
    state = run.read_state("noise.split")
    if state is None or state.status != STATUS_COMPLETE:
        return None
    counts = Counter(rec["split"] for rec in run.iter_records("noise.split"))
    return {"clips": sum(counts.values()), "by_split": _ordered(dict(counts), SPLIT_ORDER)}


# -- markdown -------------------------------------------------------------------------------------


def _fmt(x: Any, nd: int = 2) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_fmt(c) if not isinstance(c, str) else c for c in row) + " |" for row in rows]
    return lines + [""]


def render_markdown(stats: Mapping[str, Any], *, title: str = "Dataset statistics") -> str:
    """``dataset_stats.md``: the tables of :func:`compute_stats`."""
    t = stats["totals"]
    d = t["duration"] or {}
    out = [f"# {title}", "", f"Computed from the `{stats['source_step']}` records.", ""]
    out += _table(
        ["clips", "hours", "mean duration (s)", "median (s)", "min (s)", "max (s)"],
        [[t["clips"], t["hours"], d.get("mean"), d.get("median"), d.get("min"), d.get("max")]],
    )
    for field in GROUP_FIELDS:
        out += [f"## Clips per {field}", ""]
        out += _table([field, "clips", "share", "hours"], [[k, v["clips"], f"{100 * v['share']:.1f} %", v["hours"]] for k, v in stats["by"][field].items()])
    for name, table in stats["cross"].items():
        row, col = name.split("_", 1)
        cols = sorted({c for r in table.values() for c in r}, key=lambda c: (SPLIT_ORDER + CELL_ORDER).index(c) if c in SPLIT_ORDER + CELL_ORDER else 99)
        out += [f"## {row} x {col} (clips)", ""]
        out += _table([row, *cols], [[r, *[table[r].get(c, 0) for c in cols]] for r in table])
    for name, dim in stats["dimensions"].items():
        out += [f"## Dimension `{name}` ({dim['kind']})", ""]
        if dim["kind"] == "scalar":
            s = dim["stats"] or {}
            out += _table(["n", "missing", "mean", "std", "p05", "median", "p95", "min", "max"],
                          [[s.get("n"), dim["missing"], s.get("mean"), s.get("std"), s.get("p05"), s.get("median"), s.get("p95"), s.get("min"), s.get("max")]])  # fmt: skip
            out += _table(["cell", "mean"], [[k, v] for k, v in dim["mean_by_cell"].items()])
        elif dim["kind"] == "categorical":
            out += _table(["value", "clips", "share"], [[k, v, f"{100 * dim['shares'][k]:.1f} %"] for k, v in dim["counts"].items()])
            values = list(dim["counts"])
            out += _table(["corpus", *values], [[c, *[row.get(v, 0) for v in values]] for c, row in dim["by_corpus"].items()])
        elif dim["kind"] == "event":
            out += _table(["events", "clips with one or more", "labels", "labels in the tail", "events in the tail"],
                          [[dim["events"], dim["clips_with"], dim["n_labels"], dim["labels_tail"]["labels"], dim["labels_tail"]["events"]]])  # fmt: skip
            out += _table(["events per clip", "clips"], list(dim["events_per_clip"].items()))
            out += _table(["label (most frequent)", "events"], dim["labels_top"])
            for field in ("category", "source"):
                if f"{field}_counts" in dim:
                    out += _table([field, "events"], list(dim[f"{field}_counts"].items()))
            if "snr" in dim:
                s = dim["snr"]
                out += _table(["SNR (dB)", "mean", "p05", "median", "p95", "min", "max"], [["", s["mean"], s["p05"], s["median"], s["p95"], s["min"], s["max"]]])
            s = dim["event_seconds"] or {}
            out += _table(["event length (s)", "mean", "median", "min", "max"], [["", s.get("mean"), s.get("median"), s.get("min"), s.get("max")]])
        elif dim["kind"] == "text":
            s = dim["words"] or {}
            out += _table(["words", "n", "missing", "mean", "p05", "median", "p95", "min", "max"],
                          [["", s.get("n"), dim["missing"], s.get("mean"), s.get("p05"), s.get("median"), s.get("p95"), s.get("min"), s.get("max")]])  # fmt: skip
    if stats["speakers"]:
        out += ["## Speakers", ""]
        out += _table(
            ["corpus", "speakers", "mean clips / speaker", "max clips", "top-10 share", "Gini", "max hours (one speaker)"],
            [[c, s["speakers"], s["clips_per_speaker"]["mean"], int(s["clips_per_speaker"]["max"]), f"{100 * s['top10_share']:.1f} %", s["gini"], s["max_hours_one_speaker"]]
             for c, s in stats["speakers"].items()],
        )  # fmt: skip
    if stats["no_speaker"]:
        out += [f"No speaker column in the manifests of: {', '.join(stats['no_speaker'])}.", ""]
    if stats["noise_pool"]:
        pool = stats["noise_pool"]
        out += ["## Noise pool", ""]
        out += _table(["clips", *pool["by_split"]], [[pool["clips"], *pool["by_split"].values()]])
    return "\n".join(out).rstrip() + "\n"
