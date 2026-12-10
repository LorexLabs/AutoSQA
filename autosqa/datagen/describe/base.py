"""What the description steps share: the clip id as record key, the run's dimensions, the backend call.

Every step of this stage keys its records by ``id`` (the clip id of the
``extract`` record). :class:`DescribeStep` loads the dimensions once, refuses a
run that declares no stage-2 text dimension, and fingerprints the dimensions
file through its datagen view (``dimensions:`` in ``run.yaml`` is a path, and
what matters is the file's content minus the questions, task ids and target
texts that only the training rows read; :mod:`autosqa.dimensions.views`). :class:`GeneratingStep` adds the backend: built
in ``__init__`` (parameter errors surface before anything is loaded), set up in
``setup()`` (only when there is work), with failures counted and gated by the
step's ``max_error_rate`` exactly like a labeler's.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from autosqa.core.checkpoint import RecordCheckpoint
from autosqa.core.errors import AutoSQAError, ContractError
from autosqa.core.io import atomic_write_text
from autosqa.core.rundir import STATUS_COMPLETE, FileView, RunDir, StepState
from autosqa.core.step import RESERVED_KEYS, Step
from autosqa.datagen.describe.backends.base import (
    ChatRequest,
    Failure,
    LLMBackend,
    build_backend,
    run_requests,
)
from autosqa.datagen.describe.config import (
    dimensions_path,
    format_ids,
    fraction,
    require_text_dimension,
    run_dimensions,
)
from autosqa.dimensions.views import DATAGEN_VIEW

__all__ = ["ERROR_FIELD", "DescribeError", "DescribeStep", "GeneratingStep", "strip_bookkeeping"]

#: Record field carrying the reason a request failed (``None`` on success).
ERROR_FIELD = "error"
_LIST_LIMIT = 20
log = logging.getLogger("autosqa.describe")


def strip_bookkeeping(rec: Mapping[str, Any]) -> dict[str, Any]:
    """``rec`` without the step framework's ``_rid`` / ``_hash``."""
    return {k: v for k, v in rec.items() if k not in RESERVED_KEYS}


class DescribeError(AutoSQAError):
    """A gate of the description stage failed (too many failed requests, too many clips without a description)."""


class DescribeStep(Step):
    """Base of the description steps; see the module docstring."""

    key_field: ClassVar[str] = "id"

    def __init__(self, run: RunDir, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        self.dims = run_dimensions(run)
        self.text_dim = require_text_dimension(run, self.dims)

    def external_files(self) -> dict[str, Path | FileView]:
        return {"dimensions": FileView(dimensions_path(self.rundir), DATAGEN_VIEW)}

    def require_fields(self, records: Sequence[Mapping[str, Any]], fields: Sequence[str], *, step: str) -> None:
        """Every record of ``step`` must carry ``fields``; offenders are listed by id."""
        for field in fields:
            bad = [str(rec.get(self.key_field, f"#{i}")) for i, rec in enumerate(records) if field not in rec]
            if bad:
                raise ContractError(
                    f"step '{self.step_name}': {len(bad)} record(s) of '{step}' lack the field '{field}': {format_ids(bad)}"
                )


class GeneratingStep(DescribeStep):
    """A description step that calls an LLM backend. Subclasses set ``backend_path`` and ``error_rate_path``.

    Failed requests. A request the backend gives up on is written as a record
    with ``error`` set and no text. With ``max_error_rate: 0`` (the default) the
    run stops at the next batch boundary -- the batch's successful (paid-for)
    answers are checkpointed first -- otherwise the rate is checked when the
    step finishes. A failed request is never *done*: as long as the step is
    not complete, the next run drops the failed rows from the progress files
    and asks again. A complete step (its failures were within the accepted
    rate) is left alone unless ``retry_failed=True`` (``--retry-failed``).
    """

    #: Dotted ``run.yaml`` path of the backend mapping, for error messages.
    backend_path: ClassVar[str]
    #: Dotted path of the step's ``max_error_rate``.
    error_rate_path: ClassVar[str]

    backend: LLMBackend
    max_error_rate: float

    def init_backend(self, backend_cfg: Any, max_error_rate: Any) -> None:
        self.backend = build_backend(backend_cfg, where=self.backend_path)
        self.max_error_rate = fraction(max_error_rate, path=self.error_rate_path)
        # The gate: not fingerprinted, recorded in the sidecar and re-evaluated on every run (core/step.py).
        self.gate_keys = (self.error_rate_path, *[k for k in self.gate_keys if k != self.error_rate_path])
        self.gate_defaults = {**self.gate_defaults, self.error_rate_path: 0.0}
        self.batch_size = self.backend.chunk  # one generate() call per checkpointed batch
        self._failed_so_far: list[tuple[str, str]] = []
        self.n_retried_rows = 0

    # -- running -----------------------------------------------------------------------

    def run(self, *, retry_failed: bool = False, **kwargs: Any) -> StepState:  # type: ignore[override]
        """:meth:`Step.run`, after forgetting the failed requests of an unfinished (or ``retry_failed``) step."""
        state = self.rundir.read_state(self.step_name)
        complete = state is not None and state.status == STATUS_COMPLETE
        if state is not None and (not complete or retry_failed):
            self.n_retried_rows = self._forget_failed(kwargs.get("shard"))
            if self.n_retried_rows and complete:
                self.rundir.records_path(self.step_name).unlink(missing_ok=True)  # re-materialize after the retry
        try:
            return super().run(**kwargs)
        finally:
            self.close_backend()

    def _forget_failed(self, shard: tuple[int, int] | None) -> int:
        """Drop the progress rows whose ``error`` is set (own shard file only when sharded); returns how many."""
        if shard is not None:
            files = [self.step_dir / f"progress.{shard[0]}.jsonl"]
        else:
            files = RecordCheckpoint.progress_files(self.step_dir)
        dropped = 0
        for path in files:
            if not path.is_file():
                continue
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            kept = []
            for line in lines:
                try:
                    failed = json.loads(line).get(ERROR_FIELD) is not None
                except (ValueError, AttributeError):
                    failed = False  # a torn last line is the checkpoint reader's business
                if failed:
                    dropped += 1
                else:
                    kept.append(line)
            if len(kept) != len(lines):
                atomic_write_text(path, "".join(kept))
        if dropped:
            log.warning("step '%s': %d failed request(s) of an earlier attempt will be asked again", self.step_name, dropped)
        return dropped

    def setup(self, cfg: dict, device: str | None) -> None:
        self.backend.device = device
        self.backend.setup()

    def ask(self, requests: Sequence[ChatRequest]) -> dict[str, tuple[str | None, str | None, str | None]]:
        """``{id: (raw text or None, error or None, finish_reason or None)}`` for ``requests``."""
        if self._failed_so_far and self.max_error_rate <= 0.0:
            # Zero tolerance: the failing batch was checkpointed (its successes are paid for); stop before the next one.
            raise self.error_gate(self._failed_so_far, len(self._failed_so_far))
        results = run_requests(self.backend, requests, step=self.step_name) if requests else {}
        out: dict[str, tuple[str | None, str | None, str | None]] = {}
        for req in requests:
            result, finish = results[req.id]
            if isinstance(result, Failure):
                out[req.id] = (None, result.reason, None)
                self._failed_so_far.append((req.id, result.reason))
            else:
                out[req.id] = (result, None, finish)
        return out

    def error_gate(self, failed: Sequence[tuple[str, str]], n_records: int) -> DescribeError:
        shown = "; ".join(f"{rid}: {reason}" for rid, reason in failed[:_LIST_LIMIT])
        more = f"; ... (+{len(failed) - _LIST_LIMIT} more)" if len(failed) > _LIST_LIMIT else ""
        rate = len(failed) / n_records if n_records else 0.0
        return DescribeError(
            f"step '{self.step_name}': {len(failed)} request(s) failed ({rate:.2%} of {n_records}), above "
            f"{self.error_rate_path} = {self.max_error_rate:.2%}: {shown}{more}. Fix the cause and run the command "
            f"again: finished requests are kept and the failed ones are asked again. To accept failures, raise "
            f"{self.error_rate_path} in run.yaml (a gate is not fingerprinted: the step stays up to date and "
            "completes on the next run)."
        )

    def check_error_rate(self, records: Sequence[Mapping[str, Any]]) -> tuple[list[tuple[str, str]], float]:
        """Failed ``(id, reason)`` pairs and their rate over ``records``; raises when the rate is above the threshold."""
        failed = [(str(r[self.key_field]), str(r[ERROR_FIELD])) for r in records if r.get(ERROR_FIELD) is not None]
        rate = len(failed) / len(records) if records else 0.0
        self.gate_measured[self.error_rate_path] = rate
        if failed and rate > self.max_error_rate:
            raise self.error_gate(failed, len(records))
        return failed, rate

    def close_backend(self) -> None:
        backend = getattr(self, "backend", None)
        if backend is not None:
            backend.close()
