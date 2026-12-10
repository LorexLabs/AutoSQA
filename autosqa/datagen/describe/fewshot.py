"""``describe.fewshot``: filter and rank the seed descriptions; a person picks the examples.

Nothing is selected automatically and no model judges the seeds (the only local
candidate would be the model that wrote them). The step computes, from the text
and the record alone:

Hard filters (a seed failing one is not a candidate; ``dropped_by`` names it)
    ``generation_failed``, ``empty``, ``multi_paragraph``,
    ``length`` (outside ``min_words``..``max_words``), ``number_or_metric_leak``
    (the run's leak detector, :mod:`autosqa.core.text.leak`).

Score (``rank``, higher is better)
    share of the dimensions that declare a ``probe`` regular expression and
    whose probe matches the text, plus the share of the clip's events whose span
    the text states (1 when the clip has none), minus 0.5 per stated span that
    matches no event, minus 0.002 per word away from ``target_words``.

It writes ``candidates.md`` -- per cell, the ``shortlist`` best candidates with
their numbers and text -- and, once ``describe.fewshot.pick`` lists ids (edit
``run.yaml`` or run ``autosqa datagen describe fewshot --pick a,b,c,d``, which
writes that key), ``fewshot_examples.json`` with the picked seeds as ``{id,
record, description}``. With ``one_per_cell`` (default) the pick must hold
exactly one survivor of every cell that has seeds. Point
``describe.examples.file`` at the written file to use it (``--use`` does that).

Record (one per seed): ``id, cell, kept, dropped_by, words, dim_covered,
dim_missing, events_gt, events_cited, events_invented, rank, picked``.

After you change the dimension set, re-seed and re-pick: the examples talk
about the dimensions that existed when they were written.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError
from autosqa.core.io import atomic_write_text
from autosqa.core.text import event_spans, stated_spans
from autosqa.datagen.describe.base import ERROR_FIELD, DescribeStep
from autosqa.datagen.describe.config import (
    EXAMPLES_FILE,
    FEWSHOT_DEFAULTS,
    FEWSHOT_SECTION,
    LEAK_SECTION,
    format_ids,
    leak_detector,
    positive_int,
    read_section,
    summary_block,
)
from autosqa.datagen.describe.seed import CELL_ORDER

__all__ = ["CANDIDATES_FILE", "EXAMPLES_FILE", "DescribeFewshot", "score_seed"]

CANDIDATES_FILE = "candidates.md"
#: A stated boundary within this many seconds of an event boundary cites that event (the describer rounds).
CITE_TOLERANCE = 0.15


def score_seed(text: str, events: list[tuple[float, float]], probes: dict[str, re.Pattern[str]], target_words: int) -> dict[str, Any]:
    """Deterministic quality signals of one seed description; no model is consulted."""
    said = stated_spans(text)

    def near(a: float, b: float, spans: list[tuple[float, float]]) -> bool:
        return any(abs(a - c) <= CITE_TOLERANCE and abs(b - d) <= CITE_TOLERANCE for c, d in spans)

    cited = sum(1 for a, b in events if near(a, b, said))
    invented = sum(1 for a, b in said if not near(a, b, events))
    hits = {name: bool(pattern.search(text)) for name, pattern in probes.items()}
    words = len(text.split())
    coverage = sum(hits.values()) / len(hits) if hits else 1.0
    rank = coverage + (cited / len(events) if events else 1.0) - 0.5 * invented - 0.002 * abs(words - target_words)
    return {
        "words": words,
        "dim_covered": sum(hits.values()),
        "dim_missing": sorted(name for name, hit in hits.items() if not hit),
        "events_gt": len(events),
        "events_cited": cited,
        "events_invented": invented,
        "rank": round(rank, 6),
    }


class DescribeFewshot(DescribeStep):
    """Whole-set step over ``describe.seed``; see the module docstring."""

    name = "describe.fewshot"
    impl_version = 1
    config_section = (FEWSHOT_SECTION, LEAK_SECTION)
    inputs = ("describe.seed",)
    batch_size = 0

    def __init__(self, run, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        cfg = read_section(run, FEWSHOT_SECTION, FEWSHOT_DEFAULTS, required=False)
        self.min_words = positive_int(cfg["min_words"], path=f"{FEWSHOT_SECTION}.min_words", allow_zero=True)
        self.max_words = positive_int(cfg["max_words"], path=f"{FEWSHOT_SECTION}.max_words")
        self.target_words = positive_int(cfg["target_words"], path=f"{FEWSHOT_SECTION}.target_words")
        self.shortlist = positive_int(cfg["shortlist"], path=f"{FEWSHOT_SECTION}.shortlist")
        if self.min_words > self.max_words:
            raise ConfigError(f"min_words {self.min_words} is above max_words {self.max_words}", path=FEWSHOT_SECTION)
        if not isinstance(cfg["one_per_cell"], bool):
            raise ConfigError(f"expected true or false, got {cfg['one_per_cell']!r}", path=f"{FEWSHOT_SECTION}.one_per_cell")
        self.one_per_cell: bool = cfg["one_per_cell"]
        pick = cfg["pick"]
        if pick is None:
            pick = []
        if isinstance(pick, str) or not isinstance(pick, list) or not all(isinstance(x, str) and x for x in pick):
            raise ConfigError(f"expected a list of seed ids, got {pick!r}", path=f"{FEWSHOT_SECTION}.pick")
        if len(set(pick)) != len(pick):
            raise ConfigError(f"an id is listed twice: {pick}", path=f"{FEWSHOT_SECTION}.pick")
        self.pick: list[str] = list(pick)
        self.detector = leak_detector(run, self.dims)
        self.probes = {spec.name: re.compile(spec.probe, re.IGNORECASE) for spec in self.dims if spec.probe}

    def outputs(self) -> dict[str, Path]:
        out = {"candidates": self.step_dir / CANDIDATES_FILE}
        if self.pick:
            out["examples"] = self.step_dir / EXAMPLES_FILE
        return out

    # -- filtering and scoring ------------------------------------------------------------------

    def _dropped_by(self, seed: dict) -> str | None:
        if seed.get(ERROR_FIELD) is not None:
            return "generation_failed"
        if seed.get("finish_reason") == "length":
            return "truncated"  # cut at the token limit: never an example
        text = (seed.get("description") or "").strip()
        if not text:
            return "empty"
        if len([p for p in text.split("\n") if p.strip()]) > 1:
            return "multi_paragraph"
        if not self.min_words <= len(text.split()) <= self.max_words:
            return "length"
        if self.detector.first(text) is not None:
            return "number_or_metric_leak"
        return None

    def process(self, batch: list[dict]) -> list[dict]:
        self.require_fields(batch, ("id", "cell", "description", "record"), step=self.inputs[0])
        outputs = []
        for seed in batch:
            text = (seed.get("description") or "").strip()
            reason = self._dropped_by(seed)
            spans = event_spans(seed["record"].get("events"), where=f"seed '{seed['id']}'")
            outputs.append(
                {
                    "id": seed["id"],
                    "cell": seed["cell"],
                    "kept": reason is None,
                    "dropped_by": reason,
                    **score_seed(text, spans, self.probes, self.target_words),
                    "picked": False,
                }
            )
        self._check_pick(outputs)
        for out in outputs:
            out["picked"] = out["id"] in self.pick
        return outputs

    def _check_pick(self, rows: list[dict]) -> None:
        if not self.pick:
            return
        where = f"{FEWSHOT_SECTION}.pick"
        by_id = {row["id"]: row for row in rows}
        unknown = [x for x in self.pick if x not in by_id]
        if unknown:
            raise ConfigError(f"id(s) that are not seeds of this run: {format_ids(unknown)}", path=where)
        rejected = [f"{x} ({by_id[x]['dropped_by']})" for x in self.pick if not by_id[x]["kept"]]
        if rejected:
            raise ConfigError(f"id(s) that did not survive the hard filters: {format_ids(rejected)}", path=where)
        if self.one_per_cell:
            cells = sorted({row["cell"] for row in rows})
            got = Counter(by_id[x]["cell"] for x in self.pick)
            if sorted(got) != cells or any(n != 1 for n in got.values()):
                raise ConfigError(
                    f"the pick must hold exactly one example of every cell {cells}; got {dict(got)} "
                    f"(set {FEWSHOT_SECTION}.one_per_cell: false to pick freely)",
                    path=where,
                )

    # -- files --------------------------------------------------------------------------------------

    def finalize(self, records: list[dict]) -> None:
        seeds = {rec["id"]: rec for rec in self.rundir.iter_records(self.inputs[0])}
        kept = [row for row in records if row["kept"]]
        dropped = Counter(row["dropped_by"] for row in records if not row["kept"])
        cells = [c for c in CELL_ORDER if any(r["cell"] == c for r in records)]
        cells += sorted({r["cell"] for r in records} - set(cells))
        atomic_write_text(self.step_dir / CANDIDATES_FILE, self._candidates_md(records, kept, dropped, cells, seeds))
        if self.pick:
            by_id = {row["id"]: row for row in records}
            self._check_pick(records)
            examples = [
                {"id": x, "record": seeds[x]["record"], "description": seeds[x]["description"].strip()}
                for x in self.pick
                if by_id[x]["kept"]
            ]
            atomic_write_text(self.step_dir / EXAMPLES_FILE, json.dumps(examples, ensure_ascii=False, indent=1) + "\n")
        items: list[tuple[str, Any]] = [
            ("records in / out", f"{len(records)} / {len(records)}"),
            ("survived the hard filters", f"{len(kept)} of {len(records)}"),
        ]
        items += [(f"dropped: {reason}", n) for reason, n in dropped.most_common()]
        items += [(f"cell {c}", f"{sum(1 for r in kept if r['cell'] == c)} survivor(s)") for c in cells]
        items += [
            ("probes", ", ".join(self.probes) or "none declared (the coverage term of the rank is constant)"),
            ("stale progress rows ignored", self.n_stale_ignored),
            ("shortlist", str(self.step_dir / CANDIDATES_FILE)),
        ]
        notes = []
        if self.pick:
            items.append(("examples written", f"{self.step_dir / EXAMPLES_FILE} ({len(self.pick)} picked: {format_ids(self.pick)})"))
        else:
            notes.append(
                "no pick yet: read the shortlist, then run 'autosqa datagen describe fewshot --run <DIR> --pick <id>,<id>,...'"
            )
        empty = [c for c in cells if not any(r["cell"] == c for r in kept)]
        if empty:
            notes.append(f"cell(s) without any survivor: {format_ids(empty)}; the prompt would ship without an example for them")
        print(summary_block(self.step_name, items, notes), flush=True)

    def _candidates_md(self, records: list[dict], kept: list[dict], dropped: Counter, cells: list[str], seeds: dict[str, dict]) -> str:
        n_probes = len(self.probes)
        lines = [
            "# Few-shot shortlist: pick ONE per cell",
            "",
            f"`{len(kept)}` of `{len(records)}` seeds survived the hard filters (length {self.min_words}-{self.max_words} words, "
            "single paragraph, no metric/number leak)."
            + ("".join(f" Dropped {reason}: {n}." for reason, n in dropped.most_common())),
            "The ranking is deterministic: dimensions named + events correctly timed, minus invented intervals, with a mild "
            f"pull toward {self.target_words} words. No model judged these.",
            "",
            "Confirm with:",
            "",
            "```",
            "autosqa datagen describe fewshot --run <DIR> --pick " + ",".join(f"<{c}_id>" for c in cells),
            "```",
        ]
        for cell in cells:
            rows = sorted((r for r in kept if r["cell"] == cell), key=lambda r: (-r["rank"], r["id"]))
            lines += ["", f"## {cell}  ({len(rows)} survivors)", ""]
            if not rows:
                lines.append("**No survivor in this cell.** The prompt would ship without a worked example for it.")
                continue
            for i, row in enumerate(rows[: self.shortlist], 1):
                missing = f" (missing: {', '.join(row['dim_missing'])})" if row["dim_missing"] else ""
                invented = f" · **{row['events_invented']} invented interval(s)**" if row["events_invented"] else ""
                lines += [
                    f"### {i}. `{row['id']}`" + ("  (picked)" if row["picked"] else ""),
                    "",
                    f"- rank {row['rank']:.3f} · {row['words']} words · dimensions named {row['dim_covered']}/{n_probes}{missing}"
                    f" · events cited {row['events_cited']}/{row['events_gt']}{invented}",
                    "",
                    "> " + seeds[row["id"]]["description"].strip().replace("\n", " "),
                    "",
                ]
        return "\n".join(lines).rstrip("\n") + "\n"
