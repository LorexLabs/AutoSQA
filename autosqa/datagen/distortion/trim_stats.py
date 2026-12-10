"""``autosqa datagen inject trim-stats``: measure what a trimming setting would inject, before choosing it.

For a random sample of rows of the sampling plan, the noise clip is loaded and
the configured placement is run exactly as the ``inject`` step would run it
(same per-clip random stream, same draws), once per cell of a grid over
``trim_rel_db`` x ``trim_pad`` x ``retrim_slice``. Nothing is mixed or written
except the report. For every grid cell the slices that *would* be injected are
measured against one fixed yardstick (``measure_rel_db`` under the slice's
loudest 10 ms frame):

``lead_sec`` / ``trail_sec``
    Quiet time at the beginning / end of the slice: the part of the labelled
    interval during which nothing is audible yet, or any more.
``quiet_share``
    ``(lead + trail) / slice duration``.
``active_ratio``
    Share of the slice's frames above the yardstick (what ``min_active_ratio``
    would be compared with).
``span_sec``
    Duration of the labelled interval.

The speech duration is taken from the manifest (the step uses the decoded
length; the two agree to the millisecond), and levels are always measured with
the numpy backend: these are statistics, not audio. Meant to be run inside a
batch job: it decodes ``n`` noise clips once each.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from itertools import product
from typing import Any

import numpy as np

from autosqa.core.errors import ConfigError
from autosqa.core.io import atomic_write_json
from autosqa.core.rundir import RunDir
from autosqa.datagen.distortion.base import build_placement
from autosqa.datagen.distortion.inject import Inject
from autosqa.datagen.distortion.mixing import DEFAULT_FRAME, NumpyDSP, active_ratio, active_span, load_float32
from autosqa.datagen.noise_prep.catalog import resolve_noise_path, source_roots

__all__ = ["DEFAULT_PADS", "DEFAULT_REL_DBS", "REPORT_NAME", "format_table", "trim_stats"]

REPORT_NAME = "inject_trim_stats.json"
DEFAULT_REL_DBS = (-40.0, -35.0, -30.0, -25.0, -20.0)
DEFAULT_PADS = (0.30, 0.15, 0.05, 0.0)
_QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.99)


def _quantiles(values: Sequence[float]) -> dict[str, float | None]:
    if not len(values):
        return {f"p{int(q * 100):02d}": None for q in _QUANTILES} | {"max": None}
    arr = np.asarray(values, dtype=np.float64)
    out: dict[str, float | None] = {f"p{int(q * 100):02d}": round(float(np.quantile(arr, q)), 4) for q in _QUANTILES}
    out["max"] = round(float(arr.max()), 4)
    return out


def trim_stats(
    run: RunDir,
    *,
    n: int = 2000,
    seed: int = 0,
    rel_dbs: Sequence[float] = DEFAULT_REL_DBS,
    pads: Sequence[float] = DEFAULT_PADS,
    retrim: Sequence[bool] = (False, True),
    measure_rel_db: float = -40.0,
) -> dict[str, Any]:
    """Run the grid on ``n`` sampled plan rows; write ``<run>/reports/inject_trim_stats.json`` and return the report."""
    if n < 1:
        raise ConfigError(f"--n must be positive, got {n}")
    step = Inject(run)
    settings = step.settings
    if not settings.noise_enabled or settings.placement is None:
        raise ConfigError("the cells of this run give noise no share; there is nothing to place", path="cells")
    step.collect_inputs()  # the plan and the catalog must be complete and up to date
    rows = [r for r in step.iter_inputs() if r["noise"] is not None]
    sample = random.Random(seed).sample(rows, min(n, len(rows)))
    dsp = NumpyDSP()
    sr = settings.sample_rate

    grid = []
    for rel_db, pad, again in product(rel_dbs, pads, retrim):
        entry = {**settings.placement, "trim_rel_db": float(rel_db), "trim_pad": float(pad), "retrim_slice": bool(again)}
        placement = build_placement(entry, "noise.placement")
        hook = getattr(placement, "setup", None)
        if callable(hook):
            hook(dsp)
        grid.append({"trim_rel_db": float(rel_db), "trim_pad": float(pad), "retrim_slice": bool(again), "placement": placement})
    measures: list[dict[str, list[float]]] = [
        {"lead_sec": [], "trail_sec": [], "quiet_share": [], "active_ratio": [], "span_sec": []} for _ in grid
    ]

    roots = source_roots(run)
    for row in sample:
        event = row["noise"]["event"]
        raw, native_sr = load_float32(resolve_noise_path(roots, event["source"], event["src_path"], what=f"{row['file_id']}: noise event"))
        noise = dsp.resample(dsp.downmix(raw), native_sr, sr)
        speech_dur = float(row["duration"])
        for cell, got in zip(grid, measures, strict=True):
            rng = random.Random(f"{settings.seed}:{row['file_id']}")
            rng.random()  # the cell draw precedes the placement in the clip's stream
            span = cell["placement"].place(speech_dur, noise, sr, rng)
            piece = noise[span.src_offset : span.src_offset + span.src_len]
            mask = dsp.active_frames(piece, sr, measure_rel_db, DEFAULT_FRAME)
            lo, hi = active_span(mask, piece.size, sr, DEFAULT_FRAME)
            lead, trail = lo / sr, (piece.size - hi) / sr
            dur = piece.size / sr
            got["lead_sec"].append(lead)
            got["trail_sec"].append(trail)
            got["quiet_share"].append((lead + trail) / dur if dur else 0.0)
            got["active_ratio"].append(active_ratio(mask))
            got["span_sec"].append(dur)

    cells = []
    for cell, got in zip(grid, measures, strict=True):
        spans = got["span_sec"]
        cells.append(
            {
                "trim_rel_db": cell["trim_rel_db"],
                "trim_pad": cell["trim_pad"],
                "retrim_slice": cell["retrim_slice"],
                "n": len(spans),
                **{name: _quantiles(values) for name, values in got.items()},
                "share_shorter_than_0.5s": round(sum(v < 0.5 for v in spans) / len(spans), 4) if spans else None,
                "share_active_below_0.5": round(sum(v < 0.5 for v in got["active_ratio"]) / len(spans), 4) if spans else None,
            }
        )
    report = {
        "n_plan_rows": len(rows),
        "n_sampled": len(sample),
        "sample_seed": seed,
        "measure_rel_db": measure_rel_db,
        "placement": {k: v for k, v in settings.placement.items() if k not in ("trim_rel_db", "trim_pad", "retrim_slice")},
        "grid": cells,
    }
    path = run.path / "reports" / REPORT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, report)
    report["report_path"] = str(path)
    return report


def format_table(report: dict[str, Any]) -> str:
    """The printed table of :func:`trim_stats` (seconds unless noted)."""
    lines = [
        f"== inject trim-stats: {report['n_sampled']} of {report['n_plan_rows']} plan rows, "
        f"measured at {report['measure_rel_db']} dB under each slice's loudest frame ==",
        f"  {'rel_db':>7} {'pad':>5} {'retrim':>6} | {'lead p50':>8} {'p90':>6} {'p99':>6} | {'trail p50':>9} {'p90':>6} {'p99':>6} | "
        f"{'quiet% p50':>10} {'p90':>6} | {'active p10':>10} {'p50':>5} | {'span p50':>8} {'<0.5s%':>7}",
    ]

    def num(value: float | None, width: int, scale: float = 1.0, digits: int = 2) -> str:
        return f"{'n/a':>{width}}" if value is None else f"{value * scale:>{width}.{digits}f}"

    for c in report["grid"]:
        lines.append(
            f"  {c['trim_rel_db']:>7.1f} {c['trim_pad']:>5.2f} {str(c['retrim_slice']).lower():>6} | "
            f"{num(c['lead_sec']['p50'], 8)} {num(c['lead_sec']['p90'], 6)} {num(c['lead_sec']['p99'], 6)} | "
            f"{num(c['trail_sec']['p50'], 9)} {num(c['trail_sec']['p90'], 6)} {num(c['trail_sec']['p99'], 6)} | "
            f"{num(c['quiet_share']['p50'], 10, 100.0, 1)} {num(c['quiet_share']['p90'], 6, 100.0, 1)} | "
            f"{num(c['active_ratio']['p10'], 10)} {num(c['active_ratio']['p50'], 5)} | "
            f"{num(c['span_sec']['p50'], 8)} {num(c['share_shorter_than_0.5s'], 7, 100.0, 1)}"
        )
    lines.append(f"  report: {report.get('report_path', '-')}")
    return "\n".join(lines)
