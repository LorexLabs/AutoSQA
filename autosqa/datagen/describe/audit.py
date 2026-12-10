"""``autosqa datagen describe audit``: re-check the final descriptions; a command, not a step.

It reads the complete, up-to-date ``dataset`` step and runs the detectors of
``describe.collect`` again, read-only, over every record -- the same code, so
the audit and the collect step cannot drift apart:

``empty``             no description text
``leak``              a number or metric name (:mod:`autosqa.core.text.leak`)
``runon``             a run-on marker (the prompt replayed inside the description)
``example_overlap``   a stated time span that is one of the few-shot examples' events and not the clip's own
``unsupported_span``  a stated time span that matches no event of the clip

Every detector has a threshold under ``describe.audit`` (``max_empty``,
``max_leak``, ``max_runon``, ``max_example_overlap``, ``max_unsupported_span``;
fractions of the records, default 0: any hit fails). The
report ``<run>/reports/describe_audit.json`` lists the offending ids per
detector (all of them), the word statistics and, as information only, the
share of descriptions that repeat a run of ``overlap_ngram`` words of an
example verbatim -- descriptions written from worked examples share much of
their phrasing, so that share is a style indicator, not a defect count. The
command prints a readable block and exits 1 when a gate fails.

Every check is derived from the declared dimensions, the prompt texts or the
clip's record -- nothing is matched against a list of previously seen failures;
whether the prose semantically contradicts the record is measured by the
extraction-based faithfulness check of the evaluation stage, not by patterns.

Run it after every regeneration: the truncation repair is a post-generation
step, so freshly generated text always has to pass through ``describe.collect``
before it is clean.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, ContractError, StaleUpstreamError
from autosqa.core.io import atomic_write_json
from autosqa.core.rundir import STATUS_COMPLETE, RunDir
from autosqa.datagen.describe.collect import build_checker, word_stats
from autosqa.datagen.describe.config import (
    AUDIT_DEFAULTS,
    AUDIT_SECTION,
    format_ids,
    fraction,
    positive_int,
    read_section,
    require_text_dimension,
    run_dimensions,
    summary_block,
)

__all__ = ["DETECTORS", "REPORT_NAME", "AuditReport", "run_audit"]

REPORT_NAME = "describe_audit.json"
DATASET_STEP = "dataset"
#: Detector name -> the reasons of :meth:`DescriptionChecker.issues` it counts.
DETECTORS = {
    "empty": ("empty",),
    "leak": ("leak:",),
    "runon": ("runon",),
    "example_overlap": ("example_span",),
    "unsupported_span": ("unsupported_span",),
    # everything else the checker can say about a final text: several paragraphs, out of the length limits
    "shape": ("think_residue", "multi_paragraph", "too_short", "too_long", "truncated_too_short"),
}


@dataclass
class AuditReport:
    path: Path
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.data["ok"])

    def render(self) -> str:
        d = self.data
        items: list[tuple[str, Any]] = [("records", d["n_records"])]
        for name, det in d["detectors"].items():
            verdict = "ok" if det["ok"] else "FAILED"
            shown = f": {format_ids(det['ids'], 5)}" if det["ids"] else ""
            items.append((name, f"{det['n']} ({det['share']:.4%}); max {det['max']:.4%} -> {verdict}{shown}"))
        words = d["words"]
        if words:
            items.append(("words", f"min {words['min']}  p05 {words['p05']}  p50 {words['p50']}  p95 {words['p95']}  max {words['max']}"))
        if d["example_phrasing"] is not None:
            ep = d["example_phrasing"]
            items.append((f"repeat {ep['ngram']} words of an example", f"{ep['n']} ({ep['share']:.2%}) -- information only"))
        items.append(("verdict", "ok" if d["ok"] else "FAILED"))
        return summary_block("describe audit", items, d["leak_examples"])


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def run_audit(run: RunDir) -> AuditReport:
    """Audit ``steps/dataset`` of ``run`` and write ``reports/describe_audit.json``."""
    dims = run_dimensions(run)
    text_dim = require_text_dimension(run, dims)
    cfg = read_section(run, AUDIT_SECTION, AUDIT_DEFAULTS, required=False)
    thresholds = {name: fraction(cfg[f"max_{name}"], path=f"{AUDIT_SECTION}.max_{name}") for name in DETECTORS}
    ngram = cfg["overlap_ngram"]
    if ngram is not None:
        positive_int(ngram, path=f"{AUDIT_SECTION}.overlap_ngram")

    state = run.read_state(DATASET_STEP)
    if state is None or state.status != STATUS_COMPLETE:
        raise StaleUpstreamError("describe audit", DATASET_STEP, "it is not complete; run 'autosqa datagen dataset' first")
    stale = run.stale_reasons(state)
    if stale:
        raise StaleUpstreamError("describe audit", DATASET_STEP, f"it is stale: {'; '.join(stale)}; re-run 'autosqa datagen dataset'")

    checker, _collect_cfg, examples, examples_file = build_checker(run, dims)
    example_grams = set().union(*[_ngrams(_words(ex["description"]), ngram) for ex in examples]) if ngram and examples else set()
    example_ids = {ex["id"] for ex in examples}

    hits: dict[str, list[str]] = {name: [] for name in DETECTORS}
    leak_examples: list[str] = []
    texts: list[str] = []
    n = n_phrasing = 0
    for rec in run.iter_records(DATASET_STEP):
        n += 1
        if "id" not in rec or "events" not in rec or text_dim.name not in rec:
            raise ContractError(f"describe audit: a '{DATASET_STEP}' record lacks 'id', 'events' or '{text_dim.name}' ({rec.get('id')!r})")
        text = rec[text_dim.name] or ""
        if text.strip():
            texts.append(text)
        reasons = checker.issues(text, rec["events"], where=f"clip '{rec['id']}'")
        for name, prefixes in DETECTORS.items():
            if any(r == p or (p.endswith(":") and r.startswith(p)) for r in reasons for p in prefixes):
                hits[name].append(rec["id"])
        leaks = [r for r in reasons if r.startswith("leak:")]
        if leaks and len(leak_examples) < 10:
            hit = checker.detector.first(text)
            leak_examples.append(f"leak in {rec['id']}: {', '.join(leaks)} (\"{hit.match if hit else ''}\")")
        if example_grams and rec["id"] not in example_ids and _ngrams(_words(text), ngram) & example_grams:
            n_phrasing += 1
    if n == 0:
        raise ContractError(f"describe audit: step '{DATASET_STEP}' has no records")

    detectors = {}
    for name, ids in hits.items():
        share = len(ids) / n
        detectors[name] = {"n": len(ids), "share": share, "max": thresholds[name], "ok": share <= thresholds[name], "ids": ids}
    data = {
        "run": str(run.path),
        "step": DATASET_STEP,
        "text_dimension": text_dim.name,
        "n_records": n,
        "ok": all(det["ok"] for det in detectors.values()),
        "detectors": detectors,
        "words": word_stats(texts),
        "example_phrasing": {"ngram": ngram, "n": n_phrasing, "share": n_phrasing / n} if example_grams else None,
        "examples_file": str(examples_file) if examples_file else None,
        "leak_patterns": checker.detector.describe(),
        "runon_pattern": checker.runon.pattern,
        "leak_examples": leak_examples,
    }
    path = run.path / "reports" / REPORT_NAME
    atomic_write_json(path, data)
    return AuditReport(path=path, data=data)


def audit_defaults_consistent() -> None:
    """Every detector has its ``max_<name>`` key (checked at import so that a new detector cannot lack a threshold)."""
    missing = [f"max_{name}" for name in DETECTORS if f"max_{name}" not in AUDIT_DEFAULTS]
    if missing:
        raise ConfigError(f"AUDIT_DEFAULTS lacks {missing}")


audit_defaults_consistent()
