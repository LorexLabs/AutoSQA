"""``Step``: the unit of work of the pipeline, with resume and stale protection.

How a step decides what to (re)compute
--------------------------------------

Every stage of the pipeline (scanning a corpus, injecting distortions, running
a labeler, building prompts, ...) is a :class:`Step`. A step reads records
from its upstream steps, runs :meth:`Step.process` on them in batches, and
writes one output record per input record to ``steps/<name>/records.jsonl``.
Subclasses only write ``process()`` (plus ``setup()``/``iter_inputs()``/
``finalize()``/``external_files()`` when needed); :meth:`Step.run` is provided
and should not be overridden. Three pieces of bookkeeping make resuming safe
*by construction*, so that a checkpoint left behind by an earlier
configuration can never leak into a regenerated dataset:

**The fingerprint** answers "what was this step computed from?". It is one
hash over: the step name (with its instance id), ``impl_version``, the
:func:`~autosqa.core.config.config_hash` of the step's configuration sections
(``config_section``: one dotted ``run.yaml`` path or a tuple of them) plus the
run-level ``seed``/``sample_rate``, the fingerprints of every upstream step
(so a change anywhere upstream propagates all the way down), and the
checksums of the :meth:`Step.external_files` (for example the manifest read by
a first step that has no upstream step). Change a config key, bump
``impl_version``, regenerate an upstream step or edit an external file, and
the fingerprint changes.

**Gates are not part of the fingerprint.** The fingerprint covers everything
that changes a record; a *gate* (``labelers.<id>.max_error_rate``,
``noise.max_unplaceable``, ``data.max_missing``, ``describe.*.max_error_rate``,
``describe.collect.max_dropped``) only decides whether the step may complete,
so editing it never makes a step stale. A step lists its gates in
``gate_keys`` (dotted ``run.yaml`` paths inside its configuration sections);
those leaves are removed from the fingerprinted snapshot, and the sidecar
records them separately under ``gates`` -- the limit in force, the package
default and the value the step measured (``self.gate_measured[key]``, set in
``finalize()``). Gates are re-evaluated against the current ``run.yaml`` every
time the step runs, including the "already complete" fast path: a complete
step whose recorded measurement exceeds a gate that was lowered since fails
with :class:`~autosqa.core.errors.GateError` (and ``autosqa run verify``
reports it) instead of staying green. A step may also list a key it reads but
leaves a later step to enforce (``describe.collect.max_dropped`` is measured
by ``dataset``); it then simply does not measure it.

**The sidecar** ``steps/<name>/_step.json`` (:class:`~autosqa.core.rundir.StepState`)
records the fingerprint together with everything it was built from -- the
configuration snapshot (``{"sections": {path: value, ...}, "run": {...}}``),
per-input fingerprints and ``records.jsonl`` checksums, the external files
with their checksums -- and the step status (``running`` while work is in
progress, ``complete`` after ``records.jsonl`` was materialized, with its
``sha256``, the *input digest*: a hash of the ordered ``_hash`` values of the
input records it was built from, and the checksums of the :meth:`Step.outputs`
the step wrote in ``finalize()``). On the next run the step recomputes its
fingerprint and compares it with the sidecar:

* different fingerprint: refuse with :class:`~autosqa.core.errors.StaleStepError`,
  printing exactly which config keys, inputs, external files or
  ``impl_version`` changed. Only ``--fresh`` (``run(fresh=True)``) lets the
  step continue, and then it first deletes its own directory *and every
  downstream step directory*, so nothing computed from the old inputs survives;
* same fingerprint and ``complete``: the step is trusted only after three
  cheap re-checks -- its own ``records.jsonl`` still has the recorded
  checksum, every upstream ``records.jsonl`` still has the checksum recorded
  in ``inputs[]``, and the current input records still hash to the recorded
  input digest. If all three hold, the declared outputs are checked too: a
  missing or changed output (a deleted manifest, a hand-edited CSV) is
  rewritten by calling ``finalize()`` again on ``records.jsonl`` (``finalize``
  must therefore be idempotent) and the sidecar is updated. Otherwise the
  step falls through to the resume path below (an upstream re-materialized
  with the same fingerprint, a hand-deleted ``records.jsonl``, or a source
  file that the step forgot to declare in ``external_files()`` all end here);
* same fingerprint and ``running``: resume from the progress files.

Before any of that, each upstream step must be ``complete``, its
``records.jsonl`` must still have the checksum written in its sidecar, and
its sidecar must not be stale with respect to the current ``run.yaml``, its
own inputs or its external files (:class:`~autosqa.core.errors.StaleUpstreamError`
otherwise). A file edited behind the pipeline's back, or a downstream step
run before a changed upstream was re-run, is caught there.

**The record id** ``_rid`` makes resuming precise at the record level. Every
input record carries ``_hash`` (a hash of its payload, written by the step
that produced it). A step derives ``_rid = "<file_id>@" + combine(fingerprint,
input["_hash"])`` and stores it in each output record it appends to
``progress.jsonl``. When resuming, only progress rows whose ``_rid`` is in the
current set are reused; every other row is counted as *stale-ignored* and
reported in the sidecar's ``output.n_stale_ignored``. Since the ``_rid``
embeds both the fingerprint and the input record's content, a row written
under a different configuration, a different implementation version, or from
a since-changed input record can never be matched again. Output records also
get their own ``_hash``, which is what the next step's ``_rid`` is built from.
Keys starting with ``_`` are reserved for this bookkeeping: a record carrying
any other such key is refused, because :func:`~autosqa.core.hashing.record_hash`
would silently leave it out of ``_hash``.

Extending the pipeline
----------------------

Subclass :class:`Step`, set the class attributes (``name``, ``inputs``,
``config_section``, optionally ``impl_version``, ``key_field``,
``batch_size`` -- ``0`` for a whole-set step whose ``process()`` must see
every record at once, see :class:`Step`) and implement ``process(batch)``. Bump ``impl_version``
whenever you change what ``process`` computes for the same input; that is
what tells existing run directories their old output is no longer valid. A
step that has no upstream steps must override ``iter_inputs()`` (yielding
records that carry ``_hash``, e.g. ``record_hash(row)`` of a manifest row)
and should override ``external_files()`` (returning ``{label: path}`` for
every file it reads): the framework checksums those files into the
fingerprint and the sidecar, so a changed manifest is refused up front with a
named reason and ``autosqa run status`` shows the step as STALE. A source
step that declares nothing is still not silently wrong -- the input digest
re-check notices that the records read now differ from the ones the output was
built from and re-materializes -- but it is only caught when the step is run,
not by ``status``, and without a message naming the file. A step whose
``finalize()`` writes files besides ``records.jsonl`` (a manifest, a CSV)
declares them in ``outputs()`` so that they are checksummed into the sidecar,
checked by ``run status`` / ``run verify`` and regenerated when missing.
"""

from __future__ import annotations

import copy
import logging
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar

from autosqa import __version__
from autosqa.core.checkpoint import PROGRESS_FILE, RecordCheckpoint
from autosqa.core.config import MISSING, ConfigError, get_path, strip_gate_keys
from autosqa.core.errors import (
    ContractError,
    GateError,
    ResumeIncompleteError,
    StaleStepError,
    StaleUpstreamError,
)
from autosqa.core.hashing import combine, hash_obj, record_hash, sha256_file
from autosqa.core.registry import plugin_file
from autosqa.core.rundir import (
    RECORDS_FILE,
    STATUS_COMPLETE,
    STATUS_RUNNING,
    ExternalFile,
    FileView,
    InputRef,
    RunDir,
    StepState,
    config_diff_lines,
    external_digest,
    normalize_sections,
    utc_now,
    validate_step_name,
)

__all__ = ["RESERVED_KEYS", "Step", "describe_stale_diff", "run_step"]

log = logging.getLogger("autosqa.step")

#: The only record keys that may start with ``_``: both are written by the framework.
RESERVED_KEYS = frozenset({"_rid", "_hash"})


class Step:
    """Base class of every pipeline step; see the module docstring for the design.

    Class attributes to set in a subclass:

    ``name``
        Step directory name, e.g. ``"inject"`` or ``"label.nisqa"``.
    ``impl_version``
        Bump when ``process()`` semantics change (default 1).
    ``config_section``
        The dotted ``run.yaml`` path this step reads (``"noise_prep.plan"``),
        or a tuple of such paths when it reads several (``("noise_prep.plan",
        "cells")``); every listed section is part of the fingerprint. ``cfg``
        is the first one. ``None`` means the step takes no configuration.
    ``inputs``
        Upstream step names. Records iterate from ``inputs[0]`` unless
        ``iter_inputs()`` is overridden.
    ``key_field``
        Field that identifies a record (default ``"file_id"``); it prefixes
        ``_rid`` and must be unique among the input records.
    ``batch_size``
        Number of input records handed to one ``process()`` call. ``0`` means
        *whole-set*: ``process()`` receives every pending record as a single
        batch. A whole-set step is one whose output for a record depends on
        the other records (a global sampling plan, a split that balances
        groups), so per-record resume would silently change the result; such
        a step is therefore all-or-nothing -- whenever the progress rows do
        not match the current input set exactly (a record to add *or* a
        record that disappeared), all input records are recomputed, progress
        rows from the earlier attempt are discarded, and ``shard=`` is refused.
    ``gate_keys``
        Dotted ``run.yaml`` paths of the step's gates (see the module
        docstring): removed from the fingerprint, recorded in the sidecar,
        re-evaluated on every run. ``gate_defaults`` gives the package default
        of each key that may be absent from ``run.yaml``; :meth:`gate_limit`
        returns the limit in force; the step writes the measured fraction to
        ``self.gate_measured[key]`` in ``finalize()``.
    """

    name: ClassVar[str]
    impl_version: ClassVar[int] = 1
    config_section: ClassVar[str | tuple[str, ...] | None] = None
    inputs: ClassVar[tuple[str, ...]] = ()
    key_field: ClassVar[str] = "file_id"
    batch_size: ClassVar[int] = 1
    gate_keys: ClassVar[tuple[str, ...]] = ()
    gate_defaults: ClassVar[dict[str, float]] = {}

    def __init__(self, run: RunDir, *, instance_id: str | None = None):
        cls = type(self)
        base = getattr(cls, "name", None)
        if not isinstance(base, str) or not base:
            raise ContractError(f"{cls.__module__}.{cls.__qualname__} does not define a step 'name'")
        if isinstance(cls.inputs, str):
            raise ContractError(f"step '{base}': 'inputs' must be a tuple of step names, not a string")
        if int(cls.batch_size) < 0:
            raise ContractError(f"step '{base}': batch_size must be >= 1, or 0 for a whole-set step")
        self.rundir = run
        self.instance_id = instance_id
        self.step_name = validate_step_name(f"{base}@{instance_id}" if instance_id else base)
        self._cfg: dict | None = None
        #: Progress rows that matched no current input on the last ``run()`` (set before ``finalize()``).
        self.n_stale_ignored = 0
        #: ``{gate key: measured fraction}``, filled by ``finalize()``; recorded in the sidecar next to the limit.
        self.gate_measured: dict[str, float] = {}

    # -- attributes -------------------------------------------------------------

    @property
    def config_sections(self) -> tuple[str, ...]:
        """``config_section`` normalised to a tuple of dotted paths (empty when ``None``)."""
        return normalize_sections(self.config_section, self.step_name)

    @property
    def cfg(self) -> dict:
        """The step's (first) configuration section: a deep copy, loaded lazily from ``run.yaml``.

        This is the working copy handed to ``setup()``; the sidecar stores a
        separate pristine snapshot, so ``setup()`` may fill in defaults here
        without changing what the step is fingerprinted by. A step that lists
        several sections reads the others through ``self.rundir.config``.
        """
        if self._cfg is None:
            sections = self.config_sections
            self._cfg = self.rundir.config.section(sections[0]) if sections else {}
        return self._cfg

    @property
    def step_dir(self) -> Path:
        return self.rundir.step_dir(self.step_name)

    @property
    def step_class(self) -> str:
        cls = type(self)
        return f"{cls.__module__}.{cls.__qualname__}"

    # -- hooks for subclasses --------------------------------------------------

    def setup(self, cfg: dict, device: str | None) -> None:
        """Called once, right before the first batch is processed (load models, open resources).

        Optional. Not called when there is nothing to process: a run that only
        merges shards, re-materializes or finds everything up to date never
        pays for model loading.
        """

    def process(self, batch: list[dict]) -> list[dict]:
        """Compute one output record per input record, in the same order.

        Each output must carry ``key_field`` with the same value as its input.
        Output records must be JSON-serialisable (no numpy arrays) and may not
        use keys starting with ``_`` (reserved for ``_rid`` and ``_hash``).
        """
        raise NotImplementedError(f"step '{self.step_name}' must implement process()")

    def iter_inputs(self) -> Iterator[dict]:
        """Yield the input records. Default: ``records.jsonl`` of ``inputs[0]``.

        Override to join several inputs, or -- for a step without upstream steps --
        to read an external source; every yielded record must carry ``_hash``.
        The iteration must be deterministic: its ordered ``_hash`` values are
        digested into the sidecar and re-checked on the next run.
        """
        if not self.inputs:
            raise ContractError(
                f"step '{self.step_name}' has no inputs; a source step must override iter_inputs()"
            )
        yield from self.rundir.iter_records(self.inputs[0])

    def finalize(self, records: list[dict]) -> None:
        """Called with the materialized records before the sidecar is completed. Optional.

        Must be idempotent: it runs again on an unchanged, complete step
        whenever one of the files it declares in :meth:`outputs` is missing or
        was changed on disk (``self.n_stale_ignored`` is restored from the
        sidecar in that case).
        """

    def outputs(self) -> dict[str, Path]:
        """Files ``finalize()`` writes besides ``records.jsonl``, as ``{label: path}``. Optional.

        Each one is checksummed into the sidecar when the step completes;
        ``autosqa run status`` reports ``output '<label>' missing/changed``,
        ``run verify`` fails on it, and ``run()`` regenerates it by calling
        ``finalize()`` again. Every declared file must exist after
        ``finalize()`` returns.
        """
        return {}

    def external_files(self) -> dict[str, Path | FileView]:
        """Files the step reads that are not outputs of upstream steps, as ``{label: path}``.

        The framework checksums each file, folds the checksums into the
        fingerprint and records ``{label: {path, sha256}}`` in the sidecar, so
        that both ``run()`` and ``autosqa run status`` can tell when one of
        them changed. A step that depends on only part of a file returns a
        :class:`~autosqa.core.rundir.FileView` for it instead of the path: the
        checksum is then taken over that part only. A step reading a manifest returns, for example,
        ``{"manifest": Path(self.cfg["manifest"])}``. Every file must exist.
        Plug-in files named in the step's configuration sections
        (``use: ./my_plugins.py:Class``) are added automatically as
        ``plugin:<spec>``; a step never has to declare those.
        """
        return {}

    def gate_limit(self, key: str) -> float:
        """The limit in force for gate ``key``: its ``run.yaml`` value, else its package default.

        Override to apply a run-time override (a labeler's ``--max-error-rate``).
        Every gate is a fraction in ``[0, 1]``; anything else is a :class:`ConfigError`.
        """
        if key not in self.gate_keys:
            raise ContractError(f"step '{self.step_name}': {key!r} is not one of its gate_keys {list(self.gate_keys)}")
        value = get_path(self.rundir.config.raw, key)
        if value is MISSING or value is None:
            if key not in self.gate_defaults:
                raise ConfigError("missing required key (gate without a package default)", path=key, source=str(self.rundir.run_yaml))
            value = self.gate_defaults[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise ConfigError(f"a gate must be a fraction in [0, 1], got {value!r}", path=key, source=str(self.rundir.run_yaml))
        return float(value)

    # -- provided (do not override) ----------------------------------------------

    def collect_inputs(self) -> list[InputRef]:
        """Check every upstream step (complete, records unchanged, not stale) and describe it."""
        refs = []
        for upstream in self.inputs:
            state = self.rundir.read_state(upstream)
            if state is None:
                raise StaleUpstreamError(self.step_name, upstream, "it has not been run (no sidecar)")
            if state.status != STATUS_COMPLETE:
                raise StaleUpstreamError(self.step_name, upstream, f"its status is '{state.status}', not complete")
            path = self.rundir.records_path(upstream)
            if not path.exists():
                raise StaleUpstreamError(self.step_name, upstream, f"{RECORDS_FILE} is missing ({path})")
            actual = sha256_file(path)
            if actual != state.records_sha256:
                raise StaleUpstreamError(
                    self.step_name,
                    upstream,
                    f"{RECORDS_FILE} changed on disk since the step completed "
                    f"(sha256 in sidecar {state.records_sha256}, on disk {actual}); re-run '{upstream}'",
                )
            reasons = self.rundir.stale_reasons(state)
            if reasons:
                # Transitive: the first reason names the root cause when it lies further up the chain.
                root = _stale_root(reasons, upstream)
                raise StaleUpstreamError(
                    self.step_name,
                    upstream,
                    f"it is stale: {'; '.join(reasons)}; re-run '{root}' first"
                    + (f" (with --fresh, then everything below it down to '{upstream}')" if root != upstream else ""),
                )
            refs.append(
                InputRef(
                    step=upstream,
                    records_path=str(path.relative_to(self.rundir.path)),
                    fingerprint=state.fingerprint,
                    sha256=actual,
                    n_records=int(state.n_records or 0),
                )
            )
        return refs

    def config_snapshot(self) -> dict[str, Any]:
        """A deep copy of the object whose hash is the step's ``config_hash``: the sections without the gate keys."""
        keys = self.gate_keys
        if isinstance(keys, str) or not all(isinstance(k, str) and k for k in keys):
            raise ContractError(f"step '{self.step_name}': gate_keys must be a tuple of dotted run.yaml paths, got {keys!r}")
        return strip_gate_keys(copy.deepcopy(self.rundir.config.snapshot(self.config_sections)), tuple(keys))

    def _gates(self) -> dict[str, dict[str, Any]]:
        """The sidecar's ``gates`` entry: limit in force, package default and measured value per gate key."""
        out: dict[str, dict[str, Any]] = {}
        for key in self.gate_keys:
            measured = self.gate_measured.get(key)
            if measured is not None and (isinstance(measured, bool) or not isinstance(measured, (int, float))):
                raise ContractError(f"step '{self.step_name}': gate_measured[{key!r}] must be a number, got {measured!r}")
            out[key] = {
                "limit": self.gate_limit(key),
                "default": self.gate_defaults.get(key),
                "measured": None if measured is None else float(measured),
            }
        return out

    def _recheck_gates(self, old: StepState) -> list[str]:
        """Recorded measurements of a complete step against the limits in force now (empty: all pass)."""
        problems: list[str] = []
        for key, gate in old.gates.items():
            measured = gate.get("measured")
            if measured is None or key not in self.gate_keys:
                continue
            limit = self.gate_limit(key)
            if float(measured) > limit:
                problems.append(
                    f"gate {key}: measured {float(measured):.2%} is above the limit in force {limit:.2%} "
                    f"(it was {float(gate['limit']):.2%} when the step completed)"
                )
        return problems

    def fingerprint(self) -> str:
        """The step's current fingerprint (checks upstream steps first)."""
        return self._fingerprint(hash_obj(self.config_snapshot()), self.collect_inputs(), self._external())

    def run(
        self,
        *,
        fresh: bool = False,
        resume_only: bool = False,
        device: str | None = None,
        shard: tuple[int, int] | None = None,
    ) -> StepState:
        """Run (or resume) the step and return its sidecar state.

        ``fresh`` allows a stale step to discard itself and all downstream
        steps; ``resume_only`` forbids new work (only materializes);
        ``shard=(i, n)`` processes input records with ``index % n == i`` into
        ``progress.<i>.jsonl`` and returns without materializing -- a later
        un-sharded ``run()`` merges the shards and writes ``records.jsonl``.
        """
        if shard is not None:
            index, count = shard
            if count < 1 or not 0 <= index < count:
                raise ValueError(f"shard must be (i, n) with 0 <= i < n, got {shard!r}")
            if self.batch_size == 0:
                raise ContractError(f"step '{self.step_name}' is a whole-set step (batch_size = 0); it cannot be sharded")

        refs = self.collect_inputs()
        external = self._external()
        snapshot = self.config_snapshot()
        config_hash_ = hash_obj(snapshot)
        fingerprint = self._fingerprint(config_hash_, refs, external)
        new = StepState(
            step=self.step_name,
            step_class=self.step_class,
            impl_version=int(self.impl_version),
            config_hash=config_hash_,
            config_sections=self.config_sections,
            config_snapshot=snapshot,
            inputs=refs,
            external_files=external,
            fingerprint=fingerprint,
            status=STATUS_RUNNING,
            code_version=__version__,
            started_at=utc_now(),
            gates=self._gates(),
        )

        old = self.rundir.read_state(self.step_name)
        if old is not None and old.fingerprint != fingerprint:
            diff = describe_stale_diff(old, new)
            if not fresh:
                raise StaleStepError(self.step_name, diff)
            downstream = self.rundir.downstream_of(self.step_name)
            log.warning("step '%s' is stale (--fresh given):\n%s", self.step_name, diff)
            for name in [self.step_name, *downstream]:
                self.rundir.wipe_step(name)
                log.warning("removed steps/%s", name)
            old = None

        inputs = self._read_inputs(fingerprint)
        input_digest = hash_obj([rec["_hash"] for _, rec in inputs])
        if old is not None and old.status == STATUS_COMPLETE:
            problems = self._recheck_complete(old, refs, input_digest)
            if not problems:
                gate_problems = self._recheck_gates(old)
                if gate_problems:
                    raise GateError(self.step_name, gate_problems)
                stale_outputs = self._recheck_outputs(old)
                if not stale_outputs:
                    log.info("step '%s': up to date (%s records); nothing to do", self.step_name, old.n_records)
                    return old
                log.warning(
                    "step '%s': up to date, but %s; running finalize() again on %s",
                    self.step_name,
                    "; ".join(stale_outputs),
                    RECORDS_FILE,
                )
                self.n_stale_ignored = int((old.output or {}).get("n_stale_ignored", 0))
                self.finalize(list(self.rundir.iter_records(self.step_name)))
                old.outputs = self._collect_outputs()
                old.gates = self._gates()
                self.rundir.write_state(self.step_name, old)
                return old
            log.warning(
                "step '%s': sidecar says complete but %s; re-materializing from progress",
                self.step_name,
                "; ".join(problems),
            )

        self.rundir.write_state(self.step_name, new)

        done = RecordCheckpoint.load_dir(self.step_dir, key="_rid")
        current = {rid for rid, _ in inputs}
        pending = [
            (rid, rec)
            for index, (rid, rec) in enumerate(inputs)
            if rid not in done and (shard is None or index % shard[1] == shard[0])
        ]
        n_stale = sum(1 for k in done if k not in current)
        n_done = len(done) - n_stale
        if n_stale:
            log.warning(
                "step '%s': ignoring %d stale progress row(s) that no longer match any input", self.step_name, n_stale
            )
        if self.batch_size == 0 and n_done and (pending or n_stale):
            # Whole-set step: a result computed over a different input set cannot be reused, not even in part.
            log.warning(
                "step '%s': whole-set step; the progress rows do not match the current input set "
                "(%d record(s) unprocessed, %d row(s) for records that are gone): discarding all %d progress "
                "row(s) and recomputing everything",
                self.step_name,
                len(pending),
                n_stale,
                len(done),
            )
            progress = self.step_dir / PROGRESS_FILE
            if progress.exists():
                progress.unlink()
            done = {}
            pending = list(inputs)
            n_done = 0
        if resume_only and pending:
            raise ResumeIncompleteError(self.step_name, len(pending))
        log.info(
            "step '%s': %d input record(s), %d already done, %d to process%s",
            self.step_name,
            len(inputs),
            n_done,
            len(pending),
            f" (shard {shard[0]}/{shard[1]})" if shard else "",
        )

        if pending:
            self.setup(self.cfg, device)
            chunk = len(pending) if self.batch_size == 0 else self.batch_size
            if shard is None:
                checkpoint = RecordCheckpoint(self.step_dir / PROGRESS_FILE, fsync_every=chunk)
            else:
                checkpoint = RecordCheckpoint.shard(self.step_dir, shard[0], fsync_every=chunk)
            try:
                for start in range(0, len(pending), chunk):
                    batch = pending[start : start + chunk]
                    outputs = self._process_batch(batch)
                    checkpoint.extend(outputs)
                    for out in outputs:
                        done[out["_rid"]] = out
            finally:
                checkpoint.close()

        if shard is not None:
            log.info("step '%s': shard %d/%d done; not materializing", self.step_name, shard[0], shard[1])
            return new

        missing = [rid for rid, _ in inputs if rid not in done]
        if missing:
            raise ContractError(
                f"step '{self.step_name}': {len(missing)} record(s) have no output after processing "
                f"(first: {missing[0]!r})"
            )
        records = [done[rid] for rid, _ in inputs]
        n_records, digest = self.rundir.write_records(self.step_name, records)
        self.n_stale_ignored = n_stale
        self.finalize(records)
        new.status = STATUS_COMPLETE
        new.output = {
            "n_records": n_records,
            "sha256": digest,
            "n_stale_ignored": n_stale,
            "input_digest": input_digest,
        }
        new.outputs = self._collect_outputs()
        new.gates = self._gates()
        new.finished_at = utc_now()
        self.rundir.write_state(self.step_name, new)
        log.info(
            "step '%s': complete, %d record(s), %d stale progress row(s) ignored, %d output file(s)",
            self.step_name,
            n_records,
            n_stale,
            len(new.outputs),
        )
        return new

    # -- internals ---------------------------------------------------------------

    def _plugin_files(self) -> dict[str, Path]:
        """``{"plugin:<spec>": file}`` for every ``./file.py:Symbol`` string in the step's fingerprinted sections.

        Generic: a distortion, placement, labeler, LLM backend, noise or corpus
        source, selection rule or table parser given as a file is fingerprinted
        by the step that reads it, whatever the key is called, so an edit to
        the file makes the step STALE instead of quietly changing its output.
        """
        found: dict[str, Path] = {}

        def walk(node: Any) -> None:
            if isinstance(node, dict):
                for value in node.values():
                    walk(value)
            elif isinstance(node, (list, tuple)):
                for value in node:
                    walk(value)
            else:
                file = plugin_file(node)
                if file is not None:
                    found[f"plugin:{node}"] = file

        walk(self.config_snapshot().get("sections", {}))
        return found

    def _external(self) -> dict[str, ExternalFile]:
        files = self.external_files()
        if not isinstance(files, dict):
            raise ContractError(f"step '{self.step_name}': external_files() must return a dict of label -> path")
        files = {**self._plugin_files(), **files}
        out: dict[str, ExternalFile] = {}
        for label, path in files.items():
            if not isinstance(label, str) or not label:
                raise ContractError(f"step '{self.step_name}': external_files() label {label!r} must be a non-empty string")
            view = None
            if isinstance(path, FileView):
                path, view = path.path, path.view
            if not isinstance(path, (str, os.PathLike)):
                raise ContractError(
                    f"step '{self.step_name}': external file '{label}' must be a path or a FileView, got {type(path).__name__}"
                )
            file = Path(path)
            if not file.is_file():
                raise ContractError(f"step '{self.step_name}': external file '{label}' not found: {file}")
            out[label] = ExternalFile(path=self.rundir.relativize(file), sha256=external_digest(file, view), view=view)
        return out

    def _declared_outputs(self) -> dict[str, Path]:
        files = self.outputs()
        if not isinstance(files, dict):
            raise ContractError(f"step '{self.step_name}': outputs() must return a dict of label -> path")
        out: dict[str, Path] = {}
        for label, path in files.items():
            if not isinstance(label, str) or not label:
                raise ContractError(f"step '{self.step_name}': outputs() label {label!r} must be a non-empty string")
            if not isinstance(path, (str, os.PathLike)):
                raise ContractError(
                    f"step '{self.step_name}': output '{label}' must be a path, got {type(path).__name__}"
                )
            out[label] = Path(path)
        return out

    def _collect_outputs(self) -> dict[str, ExternalFile]:
        """Checksum every declared output after ``finalize()``; a declared file that does not exist is a bug."""
        out: dict[str, ExternalFile] = {}
        for label, path in self._declared_outputs().items():
            if not path.is_file():
                raise ContractError(
                    f"step '{self.step_name}': outputs() declares '{label}' at {path}, but finalize() did not write it"
                )
            out[label] = ExternalFile(path=self.rundir.relativize(path), sha256=sha256_file(path))
        return out

    def _recheck_outputs(self, old: StepState) -> list[str]:
        """Declared outputs of a complete, otherwise trusted step that must be rewritten (empty: none)."""
        problems: list[str] = []
        for label, path in self._declared_outputs().items():
            recorded = old.outputs.get(label)
            if not path.is_file():
                problems.append(f"output '{label}' is missing ({path})")
            elif recorded is None:
                problems.append(f"output '{label}' was not recorded in the sidecar")
            elif sha256_file(path) != recorded.sha256:
                problems.append(f"output '{label}' changed on disk ({path})")
        return problems

    def _fingerprint(self, config_hash_: str, refs: Sequence[InputRef], external: dict[str, ExternalFile]) -> str:
        parts = [self.step_name, str(int(self.impl_version)), config_hash_]
        parts.extend(sorted(ref.fingerprint for ref in refs))
        # One hash over the whole mapping: labels and digests cannot alias each other.
        parts.append(hash_obj({label: ext.sha256 for label, ext in external.items()}))
        return combine(*parts)

    def _read_inputs(self, fingerprint: str) -> list[tuple[str, dict]]:
        """All input records with their ``_rid``, in input order, validated and deduplicated."""
        inputs: list[tuple[str, dict]] = []
        by_key: dict[str, str] = {}
        for index, rec in enumerate(self.iter_inputs()):
            rid = self._rid(rec, index, fingerprint)
            key = rec[self.key_field]
            prior = by_key.get(key)
            if prior == rid:
                raise ContractError(f"step '{self.step_name}': duplicate input record {rid!r} (record #{index})")
            if prior is not None:
                raise ContractError(
                    f"step '{self.step_name}': duplicate input record: {self.key_field} '{key}' appears twice "
                    f"with different payloads (record #{index})"
                )
            by_key[key] = rid
            inputs.append((rid, rec))
        return inputs

    def _recheck_complete(self, old: StepState, refs: Sequence[InputRef], input_digest: str) -> list[str]:
        """Why a ``complete`` sidecar with a matching fingerprint cannot be trusted as is (empty: it can)."""
        problems: list[str] = []
        path = self.rundir.records_path(self.step_name)
        if not path.exists():
            problems.append(f"{RECORDS_FILE} is missing")
        elif sha256_file(path) != old.records_sha256:
            problems.append(f"{RECORDS_FILE} does not match the recorded sha256")
        recorded = {ref.step: ref for ref in old.inputs}
        for ref in refs:
            was = recorded.get(ref.step)
            if was is None:
                problems.append(f"input '{ref.step}' was not recorded")
            elif was.sha256 != ref.sha256:
                problems.append(f"input '{ref.step}' {RECORDS_FILE} changed (sha256 {was.sha256[:12]} -> {ref.sha256[:12]})")
        if old.input_digest != input_digest:
            problems.append("the input records differ from the ones the output was built from")
        return problems

    def _check_keys(self, rec: dict, what: str) -> None:
        bad = sorted(k for k in rec if isinstance(k, str) and k.startswith("_") and k not in RESERVED_KEYS)
        if bad:
            raise ContractError(
                f"step '{self.step_name}': {what} carries reserved field(s) {bad}; keys starting with '_' "
                f"are pipeline bookkeeping (only {sorted(RESERVED_KEYS)} are allowed) and would be left out of _hash"
            )

    def _rid(self, rec: dict, index: int, fingerprint: str) -> str:
        if not isinstance(rec, dict):
            raise ContractError(f"step '{self.step_name}': input record #{index} is not a mapping")
        key = rec.get(self.key_field)
        if not isinstance(key, str) or not key:
            raise ContractError(
                f"step '{self.step_name}': input record #{index} lacks a string key field '{self.key_field}'"
            )
        digest = rec.get("_hash")
        if not isinstance(digest, str) or not digest:
            raise ContractError(
                f"step '{self.step_name}': input record '{key}' (#{index}) carries no '_hash'; "
                "every input record must be hashed by the step that produced it"
            )
        self._check_keys(rec, f"input record '{key}' (#{index})")
        return f"{key}@{combine(fingerprint, digest)}"

    def _process_batch(self, batch: list[tuple[str, dict]]) -> list[dict]:
        outputs = self.process([rec for _, rec in batch])
        if not isinstance(outputs, list) or len(outputs) != len(batch):
            got = len(outputs) if isinstance(outputs, list) else type(outputs).__name__
            raise ContractError(
                f"step '{self.step_name}': process() must return one record per input in order "
                f"(got {got} for a batch of {len(batch)})"
            )
        stamped = []
        for (rid, rec), out in zip(batch, outputs, strict=True):
            if not isinstance(out, dict):
                raise ContractError(f"step '{self.step_name}': process() returned a {type(out).__name__}, not a dict")
            key = rec[self.key_field]
            if out.get(self.key_field) != key:
                raise ContractError(
                    f"step '{self.step_name}': output record for '{key}' carries "
                    f"{self.key_field}={out.get(self.key_field)!r}"
                )
            self._check_keys(out, f"output record for '{key}'")
            out["_rid"] = rid
            try:
                out["_hash"] = record_hash(out)
            except (TypeError, ValueError) as exc:
                raise ContractError(f"step '{self.step_name}': output record for '{key}' is not hashable: {exc}") from exc
            stamped.append(out)
        return stamped


def _stale_root(reasons: list[str], step: str) -> str:
    """The step named by a transitive ``upstream '<name>' is STALE`` reason, else ``step`` itself."""
    for reason in reasons:
        if reason.startswith("upstream '"):
            return reason[len("upstream '") :].split("'", 1)[0]
    return step


def describe_stale_diff(old: StepState, new: StepState) -> str:
    """Explain, line by line, why ``new`` has a different fingerprint than ``old``."""
    lines: list[str] = []
    if old.impl_version != new.impl_version:
        lines.append(f"impl_version {old.impl_version} -> {new.impl_version}")
    lines.extend(config_diff_lines(old.config_snapshot, new.config_snapshot))
    old_inputs = {ref.step: ref for ref in old.inputs}
    new_inputs = {ref.step: ref for ref in new.inputs}
    for name in sorted(set(old_inputs) | set(new_inputs)):
        if name not in old_inputs:
            lines.append(f"input '{name}' added")
        elif name not in new_inputs:
            lines.append(f"input '{name}' removed")
        else:
            o, n = old_inputs[name], new_inputs[name]
            if o.fingerprint != n.fingerprint:
                lines.append(f"input '{name}' fingerprint changed ({o.fingerprint[:12]} -> {n.fingerprint[:12]})")
            if o.sha256 != n.sha256:
                lines.append(
                    f"input '{name}' records changed (sha256 {o.sha256[:12]} -> {n.sha256[:12]}, "
                    f"{o.n_records} -> {n.n_records} records)"
                )
    for label in sorted(set(old.external_files) | set(new.external_files)):
        o = old.external_files.get(label)
        n = new.external_files.get(label)
        if o is None:
            lines.append(f"external file '{label}' added")
        elif n is None:
            lines.append(f"external file '{label}' removed")
        elif o.sha256 != n.sha256:
            lines.append(f"external file '{label}' changed (sha256 {o.sha256[:12]} -> {n.sha256[:12]}, {n.path})")
    if not lines:
        lines.append(
            f"fingerprint {old.fingerprint[:12]} -> {new.fingerprint[:12]} (no recorded field explains it; "
            "the sidecar may have been written by a different version of the pipeline)"
        )
    return "\n".join(f"  {line}" for line in lines)


def run_step(step_cls: type[Step], run_dir: RunDir | str | Path, *, instance_id: str | None = None, **kwargs: Any) -> StepState:
    """Construct ``step_cls`` on ``run_dir`` and run it; ``kwargs`` go to :meth:`Step.run`."""
    run = run_dir if isinstance(run_dir, RunDir) else RunDir(run_dir)
    return step_cls(run, instance_id=instance_id).run(**kwargs)
