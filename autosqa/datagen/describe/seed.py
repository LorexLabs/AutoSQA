"""``describe.seed``: zero-shot descriptions of a small stratified sample, the raw material of the few-shot examples.

The seeds are written **without** examples -- only the system prompt and the
clip's own ``[Data]`` + task block -- because they are what the examples will be
picked from (``describe.fewshot``).

Which clips
-----------
``per_cell`` clips from every cell (``clean``, ``noise_only``,
``distortion_only``, ``noise_and_distortion``; any other value of the record's
``cell`` field is its own stratum), so that every kind of clip gets a worked
example. Candidates are **all** clips of ``extract``, whatever their speech
split (``splits: [train]`` restricts them). Inside a cell the draw is spread
over ``spread_by``, a scalar dimension: clips are binned by the rounded value
(clipped to the dimension's range), every bin is shuffled and the bins are
visited round-robin, lowest first, until ``per_cell`` clips are drawn -- a cell
is never represented by its most common quality level alone. Without
``spread_by`` the cell is one shuffled bin. The generator is
``random.Random(run.seed)``; the draw depends on nothing but the ``extract``
records (and their order), ``run.seed`` and this section. A clip without a value
for ``spread_by`` is not a candidate; the count is printed.

Configuration (``describe.seed``; the three prompt texts come from ``describe.prompts``)::

    describe:
      seed:
        backend: {use: openai_compat, base_url: ..., model: ..., api_key_env: MY_KEY}
        per_cell: 100
        spread_by: overall        # optional scalar dimension (default: none)
        splits: null              # optional list of speech splits (default: all)
        max_error_rate: 0         # fraction of failed requests tolerated

Record: ``id, cell, system, prompt, description, error, record`` -- ``prompt`` is
the user turn, ``description`` the cleaned answer (``None`` when the request
failed, with the reason in ``error``) and ``record`` the ``extract`` record, so
that the chosen seeds can be written out as ``{id, record, description}``
examples.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, ContractError
from autosqa.core.text import strip_think
from autosqa.datagen.describe.backends.base import ChatRequest
from autosqa.datagen.describe.base import ERROR_FIELD, GeneratingStep, strip_bookkeeping
from autosqa.datagen.describe.config import (
    PROMPTS_SECTION,
    SEED_DEFAULTS,
    SEED_SECTION,
    format_ids,
    load_prompt_texts,
    positive_int,
    read_section,
    summary_block,
)
from autosqa.dimensions import DimensionSpec, build_user_prompt, is_missing, kind_of, render_system_prompt

__all__ = ["CELL_ORDER", "DescribeSeed", "stratified_sample"]

#: The injector's four cells, in the order they are drawn; other cell values follow, sorted.
CELL_ORDER = ("clean", "noise_only", "distortion_only", "noise_and_distortion")


def _bin_of(value: float, lo: float, hi: float) -> int:
    return int(min(max(round(value), lo), hi))


def stratified_sample(
    records: Sequence[dict[str, Any]],
    per_cell: int,
    seed: int,
    *,
    spread_by: DimensionSpec | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """``per_cell`` records per cell, spread over ``spread_by``; returns ``(picked, {cell: {pool, drawn, no_value}})``."""
    rng = random.Random(seed)
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cell[rec["cell"]].append(rec)
    cells = [c for c in CELL_ORDER if c in by_cell] + sorted(c for c in by_cell if c not in CELL_ORDER)
    picked: list[dict[str, Any]] = []
    stats: dict[str, dict[str, int]] = {}
    for cell in cells:
        pool = by_cell[cell]
        bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
        no_value = 0
        for rec in pool:
            if spread_by is None:
                bins[0].append(rec)
                continue
            value = kind_of(spread_by).value_of(rec, spread_by)
            if is_missing(value):
                no_value += 1
                continue
            lo, hi = spread_by.params["range"]
            bins[_bin_of(float(value), lo, hi)].append(rec)
        for members in bins.values():  # in order of first appearance, like the draw this reproduces
            rng.shuffle(members)
        drawn: list[dict[str, Any]] = []
        turn = 0
        target = min(per_cell, len(pool) - no_value)
        while len(drawn) < target:
            keys = [k for k in sorted(bins) if bins[k]]
            if not keys:
                break
            drawn.append(bins[keys[turn % len(keys)]].pop())
            turn += 1
        picked.extend(drawn)
        stats[cell] = {"pool": len(pool), "drawn": len(drawn), "no_value": no_value}
    return picked, stats


class DescribeSeed(GeneratingStep):
    """Seed descriptions of a stratified sample; see the module docstring."""

    name = "describe.seed"
    impl_version = 1
    config_section = (SEED_SECTION, PROMPTS_SECTION)
    inputs = ("extract",)
    backend_path = f"{SEED_SECTION}.backend"
    error_rate_path = f"{SEED_SECTION}.max_error_rate"

    def __init__(self, run, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        cfg = read_section(run, SEED_SECTION, SEED_DEFAULTS)
        self.per_cell = positive_int(cfg["per_cell"], path=f"{SEED_SECTION}.per_cell")
        self.splits = cfg["splits"]
        if self.splits is not None and (
            not isinstance(self.splits, list) or not self.splits or not all(isinstance(s, str) and s for s in self.splits)
        ):
            raise ConfigError(f"expected a non-empty list of split names or null, got {self.splits!r}", path=f"{SEED_SECTION}.splits")
        self.spread_by: DimensionSpec | None = None
        if cfg["spread_by"] is not None:
            by_name = {spec.name: spec for spec in self.dims}
            spec = by_name.get(cfg["spread_by"])
            rng = spec.params.get("range") if spec is not None else None
            if spec is None or not isinstance(rng, (list, tuple)) or len(rng) != 2:
                scalars = [s.name for s in self.dims if isinstance(s.params.get("range"), (list, tuple))]
                raise ConfigError(
                    f"'{cfg['spread_by']}' is not a declared dimension with a numeric range; choose one of {scalars} or null",
                    path=f"{SEED_SECTION}.spread_by",
                )
            self.spread_by = spec
        self.texts = load_prompt_texts(run)
        self.system = render_system_prompt(self.texts.system, self.dims)
        self.init_backend(cfg["backend"], cfg["max_error_rate"])
        self._stats: dict[str, dict[str, int]] = {}
        self._n_candidates = 0

    def external_files(self) -> dict[str, Path]:
        return {**super().external_files(), **{f"prompt:{k}": p for k, p in self.texts.paths.items()}}

    # -- which clips ---------------------------------------------------------------------

    def iter_inputs(self) -> Iterator[dict]:
        records = list(self.rundir.iter_records(self.inputs[0]))
        self.require_fields(records, ("id", "cell", "split", "events"), step=self.inputs[0])
        if self.splits is not None:
            known = {rec["split"] for rec in records}
            unknown = [s for s in self.splits if s not in known]
            if unknown:
                raise ConfigError(
                    f"split(s) {unknown} do not occur in '{self.inputs[0]}' (present: {sorted(known)})", path=f"{SEED_SECTION}.splits"
                )
            records = [rec for rec in records if rec["split"] in self.splits]
        self._n_candidates = len(records)
        picked, self._stats = stratified_sample(records, self.per_cell, self.rundir.config.seed, spread_by=self.spread_by)
        if not picked:
            raise ContractError(f"step '{self.step_name}': no clip to seed from ({self._n_candidates} candidate record(s))")
        yield from picked

    # -- generation ------------------------------------------------------------------------

    def process(self, batch: list[dict]) -> list[dict]:
        prompts = {
            rec["id"]: build_user_prompt(strip_bookkeeping(rec), self.dims, self.texts.data, self.texts.task) for rec in batch
        }
        answers = self.ask([ChatRequest(id=rid, system=self.system, user=user) for rid, user in prompts.items()])
        outputs = []
        for rec in batch:
            raw, error, finish = answers[rec["id"]]
            outputs.append(
                {
                    "id": rec["id"],
                    "cell": rec["cell"],
                    "system": self.system,
                    "prompt": prompts[rec["id"]],
                    "description": None if error is not None else strip_think(raw),
                    ERROR_FIELD: error,
                    "finish_reason": finish,
                    "record": strip_bookkeeping(rec),
                }
            )
        return outputs

    def finalize(self, records: list[dict]) -> None:
        failed, rate = self.check_error_rate(records)
        items: list[tuple[str, Any]] = [
            ("backend", f"{type(self.backend).__qualname__} ({self.backend_path})"),
            ("candidates", f"{self._n_candidates} clip(s)" + (f" of split(s) {self.splits}" if self.splits else " (every split)")),
            ("spread over", self.spread_by.name if self.spread_by else "- (plain shuffle per cell)"),
        ]
        for cell, st in self._stats.items():
            note = f", {st['no_value']} without a '{self.spread_by.name}' value" if st["no_value"] and self.spread_by else ""
            items.append((f"cell {cell}", f"pool {st['pool']}, drew {st['drawn']} of {self.per_cell} asked{note}"))
        items += [
            ("records in / out", f"{len(records)} / {len(records)}"),
            ("failed requests", f"{len(failed)} ({rate:.2%}); {self.error_rate_path} = {self.max_error_rate:.2%} -> ok"),
            ("failed rows asked again", self.n_retried_rows),
            ("stale progress rows ignored", self.n_stale_ignored),
        ]
        notes = [f"failed {rid}: {reason}" for rid, reason in failed[:20]]
        short = [cell for cell, st in self._stats.items() if st["drawn"] < self.per_cell]
        if short:
            notes.append(f"cell(s) with fewer than per_cell = {self.per_cell} clips: {format_ids(short)} (every clip of the cell was drawn)")
        print(summary_block(self.step_name, items, notes), flush=True)
