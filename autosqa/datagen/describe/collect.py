"""``describe.collect``: turn raw answers into descriptions -- clean, repair run-ons, validate, account for every drop.

Inputs: ``describe.generate`` (the raw text), ``extract`` (the clip's events: a
stated time span must match one) and ``describe.prompts`` (listed so that an
edited examples file, which makes the prompts stale, stops this step too). The
work per record is :meth:`DescriptionChecker.process
<autosqa.datagen.describe.validate.DescriptionChecker.process>`: strip
``<think>`` residue, cut a run-on at the first sentence that contradicts the
record, then validate what is left (empty, single paragraph, length,
leak, run-on marker, unsupported span).

Every check is derived from the declared dimensions, the prompt texts or the
clip's record -- nothing is matched against a list of previously seen failures;
whether the prose semantically contradicts the record is measured by the
extraction-based faithfulness check of the evaluation stage, not by patterns.

Record: ``id, description | null, status (ok | repaired | dropped), reasons[],
source`` where ``source`` is ``model``, or ``fewshot_example`` for a clip that
was not sent because it is one of the examples (it keeps the example's
description, which goes through the same validation, without repair).

Nothing is dropped silently: ``collect_report.json`` lists every dropped and
every repaired id with its reasons, the counts per reason, the word statistics
and the leak patterns in force. ``describe.collect.max_dropped`` (fraction of
clips, package default 0) is reported here and **enforced by the** ``dataset``
**step**; the ``collect`` command exits 1 when the share is above it, so a
pipeline script stops, while the step itself completes -- which is what lets
``describe regenerate`` retry the dropped clips.

Configuration (``describe.collect``; every key optional)::

    min_words: 25                 # shorter -> too_short
    max_words: null               # longer -> too_long (null: no limit)
    repair_min_words: 60          # a truncated text shorter than this is dropped, not kept as a stub
    single_paragraph: true
    span_tolerance: 0.15          # seconds
    max_dropped: 0.0              # fraction of clips that may end up without a description
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.errors import ContractError
from autosqa.core.hashing import record_hash
from autosqa.core.io import atomic_write_json
from autosqa.datagen.describe.base import ERROR_FIELD, DescribeStep
from autosqa.datagen.describe.config import (
    COLLECT_DEFAULTS,
    COLLECT_SECTION,
    EXAMPLES_SECTION,
    LEAK_SECTION,
    PROMPTS_SECTION,
    examples_uses_step,
    format_ids,
    leak_detector,
    load_prompt_texts,
    read_section,
    summary_block,
)
from autosqa.datagen.describe.prompts import SKIP_EXAMPLE, load_examples
from autosqa.datagen.describe.validate import (
    STATUS_DROPPED,
    STATUS_OK,
    STATUS_REPAIRED,
    DescriptionChecker,
    word_count,
)

__all__ = ["REPORT_FILE", "DescribeCollect", "build_checker", "word_stats"]

REPORT_FILE = "collect_report.json"
SOURCE_MODEL = "model"


def build_checker(run, dims) -> tuple[DescriptionChecker, dict[str, Any], list[dict[str, Any]], Path | None]:
    """The run's :class:`DescriptionChecker`, the ``describe.collect`` settings, the examples and their file."""
    cfg = read_section(run, COLLECT_SECTION, COLLECT_DEFAULTS, required=False)
    texts = load_prompt_texts(run)
    examples, examples_file = load_examples(run)
    checker = DescriptionChecker(
        dims=dims,
        data_template=texts.data,
        task_text=texts.task,
        detector=leak_detector(run, dims),
        collect_cfg=cfg,
        examples=examples,
        where=COLLECT_SECTION,
    )
    return checker, cfg, examples, examples_file


def word_stats(texts: Sequence[str]) -> dict[str, Any]:
    """``min / p05 / p50 / p95 / max`` of the word counts (``{}`` for no text)."""
    counts = sorted(word_count(t) for t in texts)
    if not counts:
        return {}

    def q(f: float) -> int:
        return counts[min(int(len(counts) * f), len(counts) - 1)]

    return {"n": len(counts), "min": counts[0], "p05": q(0.05), "p50": q(0.5), "p95": q(0.95), "max": counts[-1], "mean": round(statistics.fmean(counts), 1)}


class DescribeCollect(DescribeStep):
    name = "describe.collect"
    impl_version = 1
    config_section = (COLLECT_SECTION, LEAK_SECTION, EXAMPLES_SECTION, PROMPTS_SECTION)
    # `max_dropped` is a gate (not fingerprinted); this step reports it, `dataset` enforces and measures it.
    gate_keys = (f"{COLLECT_SECTION}.max_dropped",)
    gate_defaults = {f"{COLLECT_SECTION}.max_dropped": 0.0}
    inputs = ("describe.generate", "describe.prompts", "extract")
    batch_size = 2000

    def __init__(self, run, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        self.checker, self.settings, self.examples, self.examples_file = build_checker(run, self.dims)
        self.max_dropped = float(self.settings["max_dropped"])
        self.examples_from_step = examples_uses_step(run)
        if self.examples_from_step:
            self.inputs = (*self.inputs, "describe.fewshot")  # a re-pick makes this step stale through the graph
        self._example_text = {ex["id"]: ex["description"] for ex in self.examples}
        self._texts = load_prompt_texts(run)

    def external_files(self) -> dict[str, Path]:
        files = {**super().external_files(), **{f"prompt:{k}": p for k, p in self._texts.paths.items() if k != "system"}}
        if self.examples_file is not None and not self.examples_from_step:
            files["examples"] = self.examples_file
        return files

    def outputs(self) -> dict[str, Path]:
        return {"report": self.step_dir / REPORT_FILE}

    # -- join: raw answer + the clip's events ------------------------------------------------------

    def iter_inputs(self) -> Iterator[dict]:
        events: dict[str, Any] = {}
        for rec in self.rundir.iter_records("extract"):
            if "id" not in rec or "events" not in rec:
                raise ContractError(f"step '{self.step_name}': an 'extract' record lacks 'id' or 'events' ({rec.get('id')!r})")
            events[rec["id"]] = rec["events"]
        rows = list(self.rundir.iter_records(self.inputs[0]))
        self.require_fields(rows, ("id", "raw", ERROR_FIELD, "skip", "finish_reason"), step=self.inputs[0])
        unknown = [r["id"] for r in rows if r["id"] not in events]
        missing = sorted(set(events) - {r["id"] for r in rows})
        if unknown or missing:
            raise ContractError(
                f"step '{self.step_name}': '{self.inputs[0]}' and 'extract' disagree: {len(unknown)} answer(s) for clips "
                f"that are not in extract ({format_ids(unknown)}); {len(missing)} clip(s) without an answer record ({format_ids(missing)})"
            )
        for r in rows:
            row = {"id": r["id"], "raw": r["raw"], ERROR_FIELD: r[ERROR_FIELD], "skip": r["skip"], "finish_reason": r["finish_reason"], "events": events[r["id"]]}
            yield {**row, "_hash": record_hash(row)}

    # -- per record --------------------------------------------------------------------------------

    def process(self, batch: list[dict]) -> list[dict]:
        outputs = []
        for rec in batch:
            rid, where = rec["id"], f"clip '{rec['id']}'"
            source = SOURCE_MODEL
            if rec["skip"] == SKIP_EXAMPLE:
                if rid not in self._example_text:
                    raise ContractError(
                        f"step '{self.step_name}': {where} was skipped as a few-shot example, but the examples file "
                        f"{self.examples_file} has no example with that id"
                    )
                source = SKIP_EXAMPLE
                outcome = self.checker.check_final(self._example_text[rid], rec["events"], where=where)
            elif rec["skip"] is not None:
                raise ContractError(f"step '{self.step_name}': {where} has an unknown skip reason {rec['skip']!r}")
            elif rec[ERROR_FIELD] is not None:
                outputs.append({"id": rid, "description": None, "status": STATUS_DROPPED, "reasons": ["generation_failed"], "source": source})
                continue
            elif rec["finish_reason"] == "length":
                # Cut at the token limit: whatever text there is ends mid-sentence; it is never a description.
                outputs.append({"id": rid, "description": None, "status": STATUS_DROPPED, "reasons": ["truncated"], "source": source})
                continue
            else:
                outcome = self.checker.process(rec["raw"], rec["events"], where=where)
            outputs.append(
                {"id": rid, "description": outcome.description, "status": outcome.status, "reasons": list(outcome.reasons), "source": source}
            )
        return outputs

    # -- report --------------------------------------------------------------------------------------

    def report(self, records: list[dict]) -> dict[str, Any]:
        n = len(records)
        by_status = Counter(r["status"] for r in records)
        dropped = {r["id"]: r["reasons"] for r in records if r["status"] == STATUS_DROPPED}
        repaired = {r["id"]: r["reasons"] for r in records if r["status"] == STATUS_REPAIRED}
        share = len(dropped) / n if n else 0.0
        return {
            "step": self.step_name,
            "n_records": n,
            "status": {s: by_status.get(s, 0) for s in (STATUS_OK, STATUS_REPAIRED, STATUS_DROPPED)},
            "from_fewshot_examples": sum(1 for r in records if r["source"] == SKIP_EXAMPLE),
            "dropped_share": share,
            "max_dropped": self.max_dropped,
            "gate_ok": share <= self.max_dropped,
            "dropped_reasons": dict(Counter(reason for reasons in dropped.values() for reason in reasons).most_common()),
            "repaired_reasons": dict(Counter(reason for reasons in repaired.values() for reason in reasons).most_common()),
            "dropped": dropped,
            "repaired": repaired,
            "words": word_stats([r["description"] for r in records if r["description"]]),
            "settings": dict(self.settings),
            "leak_patterns": self.checker.detector.describe(),
            "runon_pattern": self.checker.runon.pattern,
        }

    def finalize(self, records: list[dict]) -> None:
        report = self.report(records)
        atomic_write_json(self.step_dir / REPORT_FILE, report)
        self.gate_ok = bool(report["gate_ok"])
        st, words = report["status"], report["words"]
        verdict = "ok" if report["gate_ok"] else "ABOVE THE GATE ('datagen dataset' will refuse; see the notes)"
        items: list[tuple[str, Any]] = [
            ("records in / out", f"{len(records)} / {len(records)}"),
            ("ok / repaired / dropped", f"{st[STATUS_OK]} / {st[STATUS_REPAIRED]} / {st[STATUS_DROPPED]}"),
            ("kept from few-shot examples", report["from_fewshot_examples"]),
            ("dropped share", f"{report['dropped_share']:.4%}; {COLLECT_SECTION}.max_dropped = {self.max_dropped:.4%} -> {verdict}"),
        ]
        items += [(f"dropped: {reason}", count) for reason, count in report["dropped_reasons"].items()]
        items += [(f"repaired: {reason}", count) for reason, count in report["repaired_reasons"].items()]
        if words:
            items.append(("words", f"min {words['min']}  p05 {words['p05']}  p50 {words['p50']}  p95 {words['p95']}  max {words['max']}"))
        items += [
            ("leak patterns in force", len(report["leak_patterns"])),
            ("stale progress rows ignored", self.n_stale_ignored),
            ("report", str(self.step_dir / REPORT_FILE)),
        ]
        notes = [f"dropped {rid}: {', '.join(reasons)}" for rid, reasons in list(report["dropped"].items())[:20]]
        if len(report["dropped"]) > 20:
            notes.append(f"... {len(report['dropped']) - 20} more dropped clip(s), all listed in the report")
        if not report["gate_ok"]:
            notes.append(
                "to go on: retry the dropped clips with 'autosqa datagen describe regenerate', or accept the loss by "
                f"raising {COLLECT_SECTION}.max_dropped in run.yaml (a gate is not fingerprinted: nothing becomes stale)"
            )
        print(summary_block(self.step_name, items, notes), flush=True)
