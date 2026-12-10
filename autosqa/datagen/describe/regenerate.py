"""``describe.regenerate`` (optional): ask again for the clips ``describe.collect`` dropped.

With greedy decoding the same prompt gives the same text, so the clip's prompt
is sent again with a *corrective* paragraph appended to the user turn
(``describe.regenerate.corrective``, a text file; the shipped one forbids metric
names and digits). The answer goes through exactly the checks of
``describe.collect``. A clip that is still unusable is asked again, up to
``rounds`` times -- which only changes anything when the backend override
samples (``backend: {temperature: 0.7}``); with a greedy backend one round
decides.

Inputs: ``describe.collect`` (which clips), ``describe.prompts`` (their
prompts), ``extract`` (their events). Only clips whose ``source`` is ``model``
and whose ``status`` is ``dropped`` are input records; a run with nothing
dropped produces an empty step. The ``dataset`` step uses this step's record
instead of the collect record for every clip it holds, as soon as the step
exists.

Configuration::

    describe:
      regenerate:
        corrective: ../prompts/describe_corrective.txt   # required
        rounds: 3
        max_error_rate: 0
        backend: {max_new_tokens: 1024, max_model_len: 8192}   # overrides on top of describe.backend

Record: ``id, description | null, status, reasons[], rounds, error, source ("regenerate")``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, ContractError
from autosqa.core.hashing import record_hash
from autosqa.datagen.corpus.config import resolve_run_path
from autosqa.datagen.describe.backends.base import ChatRequest
from autosqa.datagen.describe.base import ERROR_FIELD, GeneratingStep
from autosqa.datagen.describe.collect import SOURCE_MODEL, build_checker
from autosqa.datagen.describe.config import (
    BACKEND_SECTION,
    COLLECT_SECTION,
    EXAMPLES_SECTION,
    LEAK_SECTION,
    PROMPTS_SECTION,
    REGENERATE_DEFAULTS,
    REGENERATE_SECTION,
    examples_uses_step,
    format_ids,
    positive_int,
    read_section,
    summary_block,
)
from autosqa.datagen.describe.validate import STATUS_DROPPED, STATUS_OK, STATUS_REPAIRED
from autosqa.dimensions import read_text_block

__all__ = ["CORRECTIVE_JOINER", "SOURCE_REGENERATE", "DescribeRegenerate"]

SOURCE_REGENERATE = "regenerate"
#: Between the original user turn and the corrective paragraph.
CORRECTIVE_JOINER = "\n\n"


class DescribeRegenerate(GeneratingStep):
    name = "describe.regenerate"
    impl_version = 1
    config_section = (REGENERATE_SECTION, BACKEND_SECTION, COLLECT_SECTION, LEAK_SECTION, EXAMPLES_SECTION, PROMPTS_SECTION)
    gate_keys = (f"{COLLECT_SECTION}.max_dropped",)  # read with the collect section, enforced by `dataset`
    gate_defaults = {f"{COLLECT_SECTION}.max_dropped": 0.0}
    inputs = ("describe.collect", "describe.prompts", "extract")
    backend_path = f"{REGENERATE_SECTION}.backend"
    error_rate_path = f"{REGENERATE_SECTION}.max_error_rate"

    def __init__(self, run, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        cfg = read_section(run, REGENERATE_SECTION, REGENERATE_DEFAULTS)
        self.rounds = positive_int(cfg["rounds"], path=f"{REGENERATE_SECTION}.rounds")
        self.corrective_file = resolve_run_path(run, cfg["corrective"], key=f"{REGENERATE_SECTION}.corrective")
        try:
            self.corrective = read_text_block(self.corrective_file)
        except OSError as exc:
            raise ConfigError(f"cannot read {self.corrective_file}: {exc.strerror or exc}", path=f"{REGENERATE_SECTION}.corrective") from exc
        if not self.corrective.strip():
            raise ConfigError(f"{self.corrective_file} is empty", path=f"{REGENERATE_SECTION}.corrective")
        overrides = cfg["backend"]
        if not isinstance(overrides, dict):
            raise ConfigError(f"expected a mapping of backend parameters, got {overrides!r}", path=f"{REGENERATE_SECTION}.backend")
        base = run.config.require(BACKEND_SECTION, dict)
        self.init_backend({**base, **overrides}, cfg["max_error_rate"])
        self.checker, _cfg, _examples, self.examples_file = build_checker(run, self.dims)
        self.examples_from_step = examples_uses_step(run)
        if self.examples_from_step:
            self.inputs = (*self.inputs, "describe.fewshot")

    def external_files(self) -> dict[str, Path]:
        files = {**super().external_files(), "corrective": self.corrective_file}
        if self.examples_file is not None and not self.examples_from_step:
            files["examples"] = self.examples_file
        return files

    def iter_inputs(self) -> Iterator[dict]:
        dropped = [
            rec for rec in self.rundir.iter_records("describe.collect") if rec["status"] == STATUS_DROPPED and rec["source"] == SOURCE_MODEL
        ]
        if not dropped:
            return
        wanted = {rec["id"] for rec in dropped}
        prompts = {rec["id"]: rec for rec in self.rundir.iter_records("describe.prompts") if rec["id"] in wanted}
        events = {rec["id"]: rec["events"] for rec in self.rundir.iter_records("extract") if rec["id"] in wanted}
        lost = [rid for rid in wanted if rid not in prompts or prompts[rid]["user"] is None or rid not in events]
        if lost:
            raise ContractError(f"step '{self.step_name}': dropped clip(s) without a prompt or an extract record: {format_ids(sorted(lost))}")
        for rec in dropped:
            row = {
                "id": rec["id"],
                "system": prompts[rec["id"]]["system"],
                "user": prompts[rec["id"]]["user"],
                "events": events[rec["id"]],
                "dropped_for": rec["reasons"],
            }
            yield {**row, "_hash": record_hash(row)}

    def process(self, batch: list[dict]) -> list[dict]:
        final: dict[str, dict[str, Any]] = {}
        pending = list(batch)
        for round_no in range(1, self.rounds + 1):
            answers = self.ask(
                [ChatRequest(id=r["id"], system=r["system"], user=r["user"] + CORRECTIVE_JOINER + self.corrective) for r in pending]
            )
            for rec in pending:
                raw, error, finish = answers[rec["id"]]
                if error is not None:
                    description, status, reasons = None, STATUS_DROPPED, ["generation_failed"]
                elif finish == "length":
                    description, status, reasons = None, STATUS_DROPPED, ["truncated"]
                else:
                    outcome = self.checker.process(raw, rec["events"], where=f"clip '{rec['id']}'")
                    description, status, reasons = outcome.description, outcome.status, list(outcome.reasons)
                final[rec["id"]] = {
                    "id": rec["id"],
                    "description": description,
                    "status": status,
                    "reasons": reasons,
                    "rounds": round_no,
                    ERROR_FIELD: error,
                    "finish_reason": finish,
                    "source": SOURCE_REGENERATE,
                }
            pending = [rec for rec in pending if final[rec["id"]]["status"] == STATUS_DROPPED and final[rec["id"]][ERROR_FIELD] is None]
            if not pending:
                break
        return [final[rec["id"]] for rec in batch]

    def finalize(self, records: list[dict]) -> None:
        failed, rate = self.check_error_rate(records)
        by_status = Counter(r["status"] for r in records)
        still = [r for r in records if r["status"] == STATUS_DROPPED]
        items: list[tuple[str, Any]] = [
            ("backend", f"{type(self.backend).__qualname__} ({self.backend_path})"),
            ("corrective text", str(self.corrective_file)),
            ("records in / out", f"{len(records)} / {len(records)} (the clips describe.collect dropped)"),
            ("rescued (ok / repaired)", f"{by_status.get(STATUS_OK, 0)} / {by_status.get(STATUS_REPAIRED, 0)}"),
            ("still dropped", len(still)),
            ("failed requests", f"{len(failed)} ({rate:.2%}); {self.error_rate_path} = {self.max_error_rate:.2%} -> ok"),
            ("stale progress rows ignored", self.n_stale_ignored),
        ]
        notes = [f"still dropped {r['id']} after {r['rounds']} round(s): {', '.join(r['reasons'])}" for r in still[:20]]
        if len(still) > 20:
            notes.append(f"... {len(still) - 20} more")
        print(summary_block(self.step_name, items, notes), flush=True)
