"""Exception hierarchy shared by every part of the pipeline.

Every error that stops a run must say what caused it: which step, which input,
which configuration key, and what changed. Subclasses therefore carry structured
fields and render them into their message.
"""

from __future__ import annotations


class AutoSQAError(Exception):
    """Base class for all errors raised by the pipeline."""


class ConfigError(AutoSQAError):
    """A configuration file is malformed or a required key is missing/invalid.

    ``path`` is the dotted YAML path of the offending key (``"noise.snr_db"``)
    and ``source`` the file it came from, when known.
    """

    def __init__(self, message: str, *, path: str | None = None, source: str | None = None):
        self.path = path
        self.source = source
        where = " at ".join(p for p in (source, path) if p)
        super().__init__(f"{message} ({where})" if where else message)


class ContractError(AutoSQAError):
    """A data contract between two stages is violated (missing field, wrong type)."""


class RegistryError(AutoSQAError):
    """A registry lookup or registration failed."""


class CheckpointCorruptError(AutoSQAError):
    """A progress file contains an undecodable or key-less line before its last line."""

    def __init__(self, path, line_no: int, detail: str = ""):
        self.path = str(path)
        self.line_no = line_no
        msg = f"corrupt checkpoint {self.path}: line {line_no}"
        super().__init__(f"{msg}: {detail}" if detail else msg)


class StaleUpstreamError(AutoSQAError):
    """An input step is missing, incomplete, or its records changed since it completed."""

    def __init__(self, step: str, input_step: str, reason: str):
        self.step = step
        self.input_step = input_step
        self.reason = reason
        super().__init__(f"step '{step}': input step '{input_step}' is not usable: {reason}")


class StaleStepError(AutoSQAError):
    """The step's fingerprint differs from the one recorded in its sidecar.

    ``diff`` is a human-readable, line-per-change description of what changed
    (implementation version, configuration keys, inputs). Re-run with ``--fresh``
    to discard the step directory together with every downstream step.
    """

    def __init__(self, step: str, diff: str):
        self.step = step
        self.diff = diff
        super().__init__(
            f"step '{step}' is stale; its recorded fingerprint no longer matches:\n{diff}\n"
            "Nothing was reused. Re-run with --fresh to discard this step and all downstream steps."
        )


class GateError(AutoSQAError):
    """A complete step no longer passes one of its gates against the current ``run.yaml``.

    A gate (``Step.gate_keys``) never changes a record and is therefore not
    fingerprinted; it is re-evaluated on every run. ``problems`` lists one
    line per violated gate: the key, the measured value and the current limit.
    """

    def __init__(self, step: str, problems: list[str]):
        self.step = step
        self.problems = list(problems)
        super().__init__(
            f"step '{step}' is complete but no longer passes its gate(s) against the current run.yaml:\n"
            + "\n".join(f"  {p}" for p in self.problems)
            + "\nA gate is not fingerprinted: raise it in run.yaml (the step stays up to date), or fix the cause and "
            "recompute the failed records (a description step: --retry-failed; otherwise remove steps/<step> and run "
            "the step again)."
        )


class ResumeIncompleteError(AutoSQAError):
    """``resume_only`` was requested but unprocessed records remain."""

    def __init__(self, step: str, pending: int):
        self.step = step
        self.pending = pending
        super().__init__(f"step '{step}': {pending} record(s) still unprocessed; cannot materialize in resume-only mode")
