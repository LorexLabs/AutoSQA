"""Metric blocks, one per dimension kind, and their markdown tables.

Each block takes aligned ``(reference, prediction)`` answers of one dimension, in
row order, and returns a JSON-ready dict:

``scalar``       ``PCC``, ``SRCC``, ``MAE`` over the rows whose prediction has a number in
                 ``parse_range``; ``n`` (those rows), ``rows``, ``parse_rate`` = ``n / rows``.
``categorical``  ``Acc`` over all rows with a reference label (an unreadable prediction is
                 wrong); ``n``, ``unparsed``.
``event``        presence over all rows: ``tp`` / ``fp`` / ``fn`` / ``tn`` and ``P`` / ``R`` / ``F1``;
                 on the true positives only, ``mIoU`` between the first reference event and
                 the first predicted event (``eval.iou: first_span``) and ``typeAcc``, the share
                 whose labels are the same (``eval.type_relation: exact``: equal ignoring case
                 and surrounding white space, no aliases folded); ``n_typed`` and
                 ``unparsed`` (predictions that are neither an event nor the absent sentence).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from autosqa.core.errors import ConfigError
from autosqa.dimensions import DimensionSpec
from autosqa.eval.answers import EventAnswer, eval_kind, same_label
from autosqa.eval.stats import iou, mae, pcc, prf, srcc

__all__ = ["check_eval_settings", "fmt", "score_categorical", "score_events", "score_scalar", "tables_md"]

#: Values of the event ``eval`` keys that are implemented.
SUPPORTED = {"iou": ("first_span",), "type_relation": ("exact",), "collar": (None,)}


def check_eval_settings(spec: DimensionSpec) -> None:
    """Refuse an event ``eval`` setting that is not implemented (instead of ignoring it)."""
    if eval_kind(spec) != "event":
        return
    for key, allowed in SUPPORTED.items():
        value = spec.eval.get(key, allowed[0])
        if value not in allowed:
            raise ConfigError(
                f"dimension '{spec.name}': eval.{key}: {value!r} is not implemented; supported: {list(allowed)}"
            )


def score_scalar(pairs: Sequence[tuple[float, float | None]]) -> dict[str, Any]:
    """``pairs``: ``(reference, prediction or None when unparsed)`` per row."""
    used = [(g, q) for g, q in pairs if q is not None]
    xs = [g for g, _ in used]
    ys = [q for _, q in used]
    return {
        "PCC": pcc(xs, ys),
        "SRCC": srcc(xs, ys),
        "MAE": mae(used),
        "n": len(used),
        "rows": len(pairs),
        "parse_rate": len(used) / len(pairs) if pairs else None,
    }


def score_categorical(pairs: Sequence[tuple[str, str | None]]) -> dict[str, Any]:
    """``pairs``: ``(reference label, predicted label or None)`` per row with a reference label."""
    ok = sum(same_label(g, q) for g, q in pairs)
    return {
        "Acc": ok / len(pairs) if pairs else None,
        "n": len(pairs),
        "unparsed": sum(q is None for _, q in pairs),
    }


def score_events(pairs: Sequence[tuple[EventAnswer, EventAnswer]]) -> dict[str, Any]:
    """``pairs``: ``(reference answer, predicted answer)`` per row."""
    tp = fp = fn = tn = 0
    ious: list[float] = []
    hit = typed = 0
    for ref, pred in pairs:
        if ref.present and pred.present:
            tp += 1
        elif ref.present:
            fn += 1
        elif pred.present:
            fp += 1
        else:
            tn += 1
        if not (ref.present and pred.present):
            continue
        g, q = ref.first, pred.first
        ious.append(iou((g.start, g.end), (q.start, q.end)))
        if g.label.strip():
            typed += 1
            hit += same_label(g.label, q.label)
    p, r, f = prf(tp, fp, fn)
    return {
        "P": p,
        "R": r,
        "F1": f,
        "mIoU": sum(ious) / len(ious) if ious else None,
        "typeAcc": hit / typed if typed else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_typed": typed,
        "unparsed": sum(pred.unparsed for _, pred in pairs),
    }


def fmt(value: Any, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def tables_md(title: str, metrics: Mapping[str, Mapping[str, Any]], dims: Sequence[DimensionSpec]) -> str:
    """Markdown tables of ``metrics`` (dimension name -> block), one table per kind, columns in declaration order."""
    out = [f"## {title}", ""]
    by_kind: dict[str, list[DimensionSpec]] = {}
    for spec in dims:
        if spec.name in metrics:
            by_kind.setdefault(eval_kind(spec), []).append(spec)
    head = lambda specs: ["| | " + " | ".join(s.label for s in specs) + " |", "|---" + "|--:" * len(specs) + "|"]  # noqa: E731
    if specs := by_kind.get("scalar"):
        out += head(specs)
        for key in ("PCC", "SRCC", "MAE"):
            out.append(f"| **{key}** | " + " | ".join(fmt(metrics[s.name][key]) for s in specs) + " |")
        out.append("| n | " + " | ".join(str(metrics[s.name]["n"]) for s in specs) + " |")
        out.append("| parse rate | " + " | ".join(fmt(metrics[s.name]["parse_rate"]) for s in specs) + " |")
        out.append("")
    if specs := by_kind.get("event"):
        keys = ("P", "R", "F1", "mIoU", "typeAcc")
        out += ["| | " + " | ".join(keys) + " | TP / FP / FN / TN | unparsed |", "|---" + "|--:" * (len(keys) + 2) + "|"]
        for s in specs:
            m = metrics[s.name]
            out.append(
                f"| {s.label} | " + " | ".join(fmt(m[k]) for k in keys)
                + f" | {m['tp']} / {m['fp']} / {m['fn']} / {m['tn']} | {m['unparsed']} |"
            )
        out.append("")
    if specs := by_kind.get("categorical"):
        out += ["| | Acc | n | unparsed |", "|---|--:|--:|--:|"]
        for s in specs:
            m = metrics[s.name]
            out.append(f"| {s.label} | {fmt(m['Acc'])} | {m['n']} | {m['unparsed']} |")
        out.append("")
    return "\n".join(out)
