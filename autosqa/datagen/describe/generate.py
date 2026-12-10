"""``describe.generate``: send every persisted prompt to the production backend and keep the raw answer.

Input ``describe.prompts``; backend ``describe.backend``. Record: ``id, raw,
error, skip`` -- ``raw`` is the model's text exactly as returned (cleaning and
validation belong to ``describe.collect``, so they can be re-run without a
GPU), ``error`` the reason a request failed for good, ``skip`` is copied from
the prompt record (a few-shot example clip is not sent).

One batch is ``describe.backend.chunk`` prompts: one ``generate()`` call, one
checkpoint. Run one shard per GPU with ``--shard i/n`` (records ``index % n ==
i``), then run the command once more without ``--shard`` to merge.
Failed requests are counted and gated by ``describe.generate.max_error_rate``
(default 0); see :class:`~autosqa.datagen.describe.base.GeneratingStep` for how
they are retried.
"""

from __future__ import annotations

from typing import Any

from autosqa.datagen.describe.backends.base import ChatRequest
from autosqa.datagen.describe.base import ERROR_FIELD, GeneratingStep
from autosqa.datagen.describe.config import (
    BACKEND_SECTION,
    GENERATE_DEFAULTS,
    GENERATE_SECTION,
    read_section,
    summary_block,
)

__all__ = ["DescribeGenerate"]


class DescribeGenerate(GeneratingStep):
    name = "describe.generate"
    impl_version = 1
    config_section = (BACKEND_SECTION, GENERATE_SECTION)
    inputs = ("describe.prompts",)
    backend_path = BACKEND_SECTION
    error_rate_path = f"{GENERATE_SECTION}.max_error_rate"

    def __init__(self, run, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        cfg = read_section(run, GENERATE_SECTION, GENERATE_DEFAULTS, required=False)
        self.init_backend(run.config.require(BACKEND_SECTION, dict), cfg["max_error_rate"])

    def process(self, batch: list[dict]) -> list[dict]:
        self.require_fields(batch, ("id", "system", "user", "skip"), step=self.inputs[0])
        requests = [ChatRequest(id=rec["id"], system=rec["system"], user=rec["user"]) for rec in batch if rec["skip"] is None]
        answers = self.ask(requests)
        outputs = []
        for rec in batch:
            raw, error, finish = answers.get(rec["id"], (None, None, None))
            outputs.append({"id": rec["id"], "raw": raw, ERROR_FIELD: error, "skip": rec["skip"], "finish_reason": finish})
        return outputs

    def finalize(self, records: list[dict]) -> None:
        failed, rate = self.check_error_rate(records)
        skipped = sum(1 for r in records if r["skip"] is not None)
        items: list[tuple[str, Any]] = [
            ("backend", f"{type(self.backend).__qualname__} ({self.backend_path}), chunk {self.backend.chunk}"),
            ("records in / out", f"{len(records)} / {len(records)}"),
            ("answered", len(records) - skipped - len(failed)),
            ("hit the token limit (finish_reason=length; dropped as 'truncated' by collect)", sum(1 for r in records if r.get("finish_reason") == "length")),
            ("not sent (few-shot example clips)", skipped),
            ("failed requests", f"{len(failed)} ({rate:.2%}); {self.error_rate_path} = {self.max_error_rate:.2%} -> ok"),
            ("failed rows asked again", self.n_retried_rows),
            ("stale progress rows ignored", self.n_stale_ignored),
        ]
        notes = [f"failed {rid}: {reason}" for rid, reason in failed[:20]]
        if len(failed) > 20:
            notes.append(f"... {len(failed) - 20} more failed request(s)")
        print(summary_block(self.step_name, items, notes), flush=True)
