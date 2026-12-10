"""Run directories, step sidecars and filesystem-only staleness checks.

Layout of a run directory::

    <run>/run.yaml                       fully expanded configuration (read-only for steps)
    <run>/manifests/<CODE>.json (+.sha256)
    <run>/steps/<step>/_step.json        sidecar: what the step was computed from
    <run>/steps/<step>/progress*.jsonl   append-only checkpoints (see checkpoint.py)
    <run>/steps/<step>/records.jsonl     materialized output, one record per input record
    <run>/steps/<step>/<other files>     outputs a step writes in finalize() (declared by Step.outputs())

:class:`StepState` mirrors ``_step.json``. Everything in :class:`RunDir` is a
pure filesystem operation: :meth:`RunDir.stale_reasons` (and therefore
:meth:`RunDir.status`) decides whether a step is STALE from sidecars,
``run.yaml`` and the files named in the sidecar alone, without importing the
step's Python class (the sidecar stores the dotted paths of the
configuration sections the step read, a snapshot of them, and the paths and
checksums of the external files it read and the outputs it wrote for that
purpose). :class:`~autosqa.core.step.Step` uses the same check on its
upstream steps before reading them.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autosqa.core.config import MISSING, ConfigError, RunConfig, diff_config, get_path, strip_gate_keys
from autosqa.core.errors import AutoSQAError, ContractError
from autosqa.core.hashing import hash_obj, sha256_file
from autosqa.core.io import atomic_open, atomic_write_json
from autosqa.core.registry import FILE_VIEWS

__all__ = [
    "RECORDS_FILE",
    "STEP_FILE",
    "ExternalFile",
    "FileView",
    "InputRef",
    "RunDir",
    "StepState",
    "StepStatus",
    "VerifyResult",
    "config_diff_lines",
    "external_digest",
    "normalize_sections",
    "utc_now",
    "validate_step_name",
]

STEP_FILE = "_step.json"
RECORDS_FILE = "records.jsonl"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"

_STEP_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.@\-]*")


def utc_now() -> str:
    """Current time as an ISO-8601 UTC string with second precision."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def validate_step_name(name: str) -> str:
    """A step name is a single directory component: letters, digits, ``_ . @ -``."""
    if not isinstance(name, str) or not _STEP_NAME_RE.fullmatch(name):
        raise ContractError(
            f"invalid step name {name!r}: use letters, digits, '_', '.', '@' or '-' and start with a letter or digit"
        )
    return name


def normalize_sections(spec: Any, step: str) -> tuple[str, ...]:
    """``Step.config_section`` (``None``, one dotted path or a tuple of them) as a tuple of distinct paths."""
    if spec is None:
        return ()
    paths = (spec,) if isinstance(spec, str) else spec
    if not isinstance(paths, (tuple, list)) or not all(isinstance(p, str) and p.strip() for p in paths):
        raise ContractError(
            f"step '{step}': config_section must be None, a dotted run.yaml path or a tuple of them, got {spec!r}"
        )
    if len(set(paths)) != len(paths):
        raise ContractError(f"step '{step}': config_section lists a path twice: {list(paths)}")
    return tuple(paths)


@dataclass
class InputRef:
    """What a step saw of one upstream step when it ran."""

    step: str
    records_path: str  # relative to the run directory
    fingerprint: str
    sha256: str
    n_records: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "records_path": self.records_path,
            "fingerprint": self.fingerprint,
            "sha256": self.sha256,
            "n_records": self.n_records,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> InputRef:
        return cls(
            step=str(d["step"]),
            records_path=str(d["records_path"]),
            fingerprint=str(d["fingerprint"]),
            sha256=str(d["sha256"]),
            n_records=int(d["n_records"]),
        )


@dataclass
class ExternalFile:
    """A file a step read (``external_files``) or wrote (``outputs``), as recorded in its sidecar.

    ``path`` is relative to the run directory when the file lies inside it,
    otherwise absolute, so that :meth:`RunDir.stale_reasons` can re-hash it.
    ``view`` is ``None`` for a plain file (``sha256`` is the file's checksum) or
    the spec of the :class:`FileView` function the step read the file through
    (``sha256`` is then :func:`external_digest` of that view).
    """

    path: str
    sha256: str
    view: str | None = None

    def to_dict(self) -> dict[str, str]:
        out = {"path": self.path, "sha256": self.sha256}
        if self.view is not None:
            out["view"] = self.view
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExternalFile:
        view = d.get("view")
        return cls(path=str(d["path"]), sha256=str(d["sha256"]), view=None if view is None else str(view))


@dataclass(frozen=True)
class FileView:
    """An external file a step reads only *part* of: ``Step.external_files()`` may return one instead of a path.

    ``view`` is a :data:`~autosqa.core.registry.FILE_VIEWS` spec (a registered
    name or ``pkg.mod:function``) of a function ``path -> JSON-serialisable
    object`` returning the part of the file the step depends on. The step is
    fingerprinted by the hash of that object instead of the file's checksum,
    so an edit outside the part (a comment, a field only a later step reads)
    makes nothing STALE. :meth:`RunDir.stale_reasons` recomputes the view, so
    ``autosqa run status`` sees the same thing the step does; a ``pkg.mod:fn``
    spec is imported on demand, so the status check needs no registration.
    Example: the dimension steps read the dimensions file through
    ``autosqa.dimensions.views:datagen_view``.
    """

    path: Path
    view: str


def external_digest(path: str | Path, view: str | None = None) -> str:
    """The checksum recorded for an external file: ``sha256`` of the file, or the hash of its ``view``."""
    if view is None:
        return sha256_file(path)
    function = FILE_VIEWS.get(view)
    return hash_obj(function(Path(path)))


@dataclass
class StepState:
    """Contents of ``steps/<step>/_step.json``.

    ``fingerprint`` is derived from ``step``, ``impl_version``, ``config_hash``,
    the input fingerprints and the checksums of ``external_files``;
    ``config_sections`` lists the dotted ``run.yaml`` paths the step read and
    ``config_snapshot`` is the exact object that ``config_hash`` hashes
    (``{"sections": {path: value, ...}, "run": ...}``) so that a later run can
    print which key changed; ``gates`` records the step's gate keys (removed
    from that snapshot, see ``Step.gate_keys``) as ``{key: {"limit", "default",
    "measured"}}`` -- the limit in force and the value measured when the step
    completed (``measured`` is ``None`` for a key the step reads but leaves
    another step to enforce). ``output`` of a complete step holds
    ``n_records``, the ``sha256`` of ``records.jsonl``, ``n_stale_ignored``
    and ``input_digest`` (a hash of the ordered ``_hash`` values of the input
    records the output was built from); ``outputs`` the other files the step
    wrote when it completed, with their checksums. Timestamps and
    ``code_version`` are informational only.
    """

    step: str
    step_class: str
    impl_version: int
    config_hash: str
    config_sections: tuple[str, ...]
    config_snapshot: dict[str, Any]
    inputs: list[InputRef]
    fingerprint: str
    status: str
    output: dict[str, Any] | None = None
    code_version: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    external_files: dict[str, ExternalFile] = field(default_factory=dict)
    outputs: dict[str, ExternalFile] = field(default_factory=dict)
    gates: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "step_class": self.step_class,
            "impl_version": self.impl_version,
            "config_hash": self.config_hash,
            "config_sections": list(self.config_sections),
            "config_snapshot": self.config_snapshot,
            "gates": {str(k): dict(v) for k, v in self.gates.items()},
            "inputs": [ref.to_dict() for ref in self.inputs],
            "external_files": {label: ext.to_dict() for label, ext in self.external_files.items()},
            "fingerprint": self.fingerprint,
            "status": self.status,
            "output": self.output,
            "outputs": {label: ext.to_dict() for label, ext in self.outputs.items()},
            "code_version": self.code_version,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StepState:
        return cls(
            step=str(d["step"]),
            step_class=str(d.get("step_class", "")),
            impl_version=int(d["impl_version"]),
            config_hash=str(d["config_hash"]),
            config_sections=tuple(str(p) for p in d.get("config_sections") or ()),
            config_snapshot=dict(d.get("config_snapshot") or {}),
            inputs=[InputRef.from_dict(x) for x in d.get("inputs") or []],
            fingerprint=str(d["fingerprint"]),
            status=str(d["status"]),
            output=d.get("output"),
            code_version=d.get("code_version"),
            started_at=d.get("started_at"),
            finished_at=d.get("finished_at"),
            external_files={
                str(label): ExternalFile.from_dict(ext) for label, ext in (d.get("external_files") or {}).items()
            },
            outputs={str(label): ExternalFile.from_dict(ext) for label, ext in (d.get("outputs") or {}).items()},
            gates={str(k): dict(v) for k, v in (d.get("gates") or {}).items()},
        )

    @property
    def n_records(self) -> int | None:
        return None if not self.output else self.output.get("n_records")

    @property
    def records_sha256(self) -> str | None:
        return None if not self.output else self.output.get("sha256")

    @property
    def input_digest(self) -> str | None:
        return None if not self.output else self.output.get("input_digest")


@dataclass
class StepStatus:
    """One row of ``autosqa run status``."""

    step: str
    status: str
    n_records: int | None
    fingerprint: str
    stale: bool
    stale_reason: str | None


@dataclass
class VerifyResult:
    """One row of ``autosqa run verify``."""

    step: str
    ok: bool
    problems: list[str]


def _fmt(value: Any) -> str:
    if value is MISSING:
        return "<absent>"
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return repr(value)


def config_diff_lines(old_snapshot: dict, new_snapshot: dict) -> list[str]:
    """Human-readable lines for every configuration key that differs between two snapshots.

    Snapshot paths ``sections.<path>.<k>`` are shown as ``<path>.<k>`` (the
    real ``run.yaml`` path) and ``run.<k>`` as is.
    """
    lines = []
    for path, old, new in diff_config(old_snapshot, new_snapshot):
        head, _, rest = path.partition(".")
        shown = (rest or "<sections>") if head == "sections" else path
        lines.append(f"config {shown}: {_fmt(old)} -> {_fmt(new)}")
    return lines


class RunDir:
    """A run directory on disk (see the module docstring for the layout)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._config: RunConfig | None = None

    def __repr__(self) -> str:
        return f"RunDir({str(self.path)!r})"

    # -- paths -------------------------------------------------------------------

    @property
    def run_yaml(self) -> Path:
        return self.path / "run.yaml"

    @property
    def steps_dir(self) -> Path:
        return self.path / "steps"

    @property
    def manifests_dir(self) -> Path:
        return self.path / "manifests"

    def step_dir(self, name: str) -> Path:
        return self.steps_dir / validate_step_name(name)

    def records_path(self, step: str) -> Path:
        return self.step_dir(step) / RECORDS_FILE

    def relativize(self, path: str | Path) -> str:
        """``path`` relative to the run directory when it lies inside it, otherwise absolute."""
        resolved = Path(path).resolve()
        try:
            return str(resolved.relative_to(self.path.resolve()))
        except ValueError:
            return str(resolved)

    def absolutize(self, path: str | Path) -> Path:
        """The inverse of :meth:`relativize`: a relative path is taken from the run directory."""
        path = Path(path)
        return path if path.is_absolute() else self.path / path

    # -- configuration -----------------------------------------------------------

    @property
    def config(self) -> RunConfig:
        """``run.yaml`` parsed once per :class:`RunDir` instance (see :meth:`reload_config`)."""
        if self._config is None:
            self._config = RunConfig.load(self.path)
        return self._config

    def reload_config(self) -> RunConfig:
        self._config = None
        return self.config

    def preset_dir(self) -> Path:
        """Directory of the preset ``run.yaml`` was expanded from (``run.provenance.preset``).

        Relative paths inside ``run.yaml`` (``dimensions``, label tables, an
        exclusion list, ...) resolve against it. ``autosqa run init`` records
        the preset's absolute path; a ``run.yaml`` without it cannot resolve
        relative paths and this raises :class:`~autosqa.core.errors.ConfigError`
        naming the key.
        """
        preset = get_path(self.config.raw, "run.provenance.preset")
        if not isinstance(preset, str) or not preset.strip():
            raise ConfigError(
                "run.provenance.preset is not recorded, so relative paths in run.yaml cannot be resolved; "
                "create the run with 'autosqa run init' or use absolute paths",
                path="run.provenance.preset",
                source=str(self.run_yaml),
            )
        return Path(preset).expanduser().resolve().parent

    # -- sidecars ----------------------------------------------------------------

    def read_state(self, step: str) -> StepState | None:
        """The step's sidecar, or ``None`` when it has none."""
        path = self.step_dir(step) / STEP_FILE
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return StepState.from_dict(data)
        except (ValueError, KeyError, TypeError) as exc:
            raise ContractError(f"unreadable step sidecar {path}: {exc}") from exc

    def write_state(self, step: str, state: StepState) -> None:
        atomic_write_json(self.step_dir(step) / STEP_FILE, state.to_dict())

    def list_steps(self) -> list[str]:
        """Names of all step directories, sorted."""
        if not self.steps_dir.is_dir():
            return []
        return sorted(p.name for p in self.steps_dir.iterdir() if p.is_dir())

    def downstream_of(self, step: str) -> list[str]:
        """Every step that (transitively) lists ``step`` among its inputs, sorted."""
        consumers: dict[str, set[str]] = {}
        for name in self.list_steps():
            state = self.read_state(name)
            if state is None:
                continue
            for ref in state.inputs:
                consumers.setdefault(ref.step, set()).add(name)
        found: set[str] = set()
        frontier = [step]
        while frontier:
            current = frontier.pop()
            for name in consumers.get(current, ()):
                if name != step and name not in found:
                    found.add(name)
                    frontier.append(name)
        return sorted(found)

    def wipe_step(self, step: str) -> None:
        """Remove ``steps/<step>`` entirely; refuses anything that is not a step directory."""
        target = self.step_dir(step)
        if not target.exists() and not target.is_symlink():
            return
        steps_root = self.steps_dir.resolve()
        if target.is_symlink() or target.resolve().parent != steps_root or not target.is_dir():
            raise ContractError(f"refusing to remove {target}: not a plain directory directly under {self.steps_dir}")
        shutil.rmtree(target)

    # -- records -----------------------------------------------------------------

    def iter_records(self, step: str) -> Iterator[dict]:
        """Yield the records of ``steps/<step>/records.jsonl`` in file order."""
        path = self.records_path(step)
        if not path.exists():
            raise ContractError(f"step '{step}' has no {RECORDS_FILE} ({path})")
        with open(path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.rstrip("\n")
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError as exc:
                    raise ContractError(f"{path}: line {line_no} is not valid JSON: {exc}") from exc
                if not isinstance(rec, dict):
                    raise ContractError(f"{path}: line {line_no} is not a JSON object")
                yield rec

    def write_records(self, step: str, records: Iterable[dict]) -> tuple[int, str]:
        """Atomically write ``records.jsonl`` for ``step``; returns ``(n_records, sha256)``."""
        path = self.records_path(step)
        n = 0
        with atomic_open(path, "w") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False))
                fh.write("\n")
                n += 1
        return n, sha256_file(path)

    # -- inspection --------------------------------------------------------------

    def stale_reasons(self, state: StepState, memo: dict[str, list[str]] | None = None) -> list[str]:
        """Why the step described by ``state`` can no longer be trusted (empty: it can).

        Pure filesystem check, needing no step class: the recorded
        ``config_hash`` against the current ``run.yaml`` (every section path
        listed in the sidecar is re-read), each recorded
        input against the upstream step's current sidecar, each external file
        against its recorded checksum, and -- for a complete step -- the
        presence of its ``records.jsonl`` (its checksum is ``verify()``'s job)
        and the presence and checksum of every recorded output file.

        Staleness is **transitive**: a step is also stale when any upstream
        step is, however far up the chain, and the reason names the first
        stale ancestor (``upstream 'inject' is STALE: config noise.snr_db:
        ...``). ``memo`` (``{step: reasons}``) caches the answer per step so
        that :meth:`status` walks a long chain once; pass the same mapping to
        every call that belongs to one inspection.
        """
        if memo is None:
            memo = {}
        if state.step in memo:
            return list(memo[state.step])
        memo[state.step] = []  # guards against a cycle in hand-edited sidecars
        reasons: list[str] = []
        snapshot = strip_gate_keys(self.config.snapshot(state.config_sections), list(state.gates))
        if hash_obj(snapshot) != state.config_hash:
            lines = config_diff_lines(state.config_snapshot, snapshot)
            reasons.extend(lines or ["config changed (no key-level diff available)"])
        for ref in state.inputs:
            upstream = self.read_state(ref.step)
            if upstream is None:
                reasons.append(f"input '{ref.step}' has no sidecar")
                continue
            if upstream.status != STATUS_COMPLETE:
                reasons.append(f"input '{ref.step}' is {upstream.status}")
            if upstream.fingerprint != ref.fingerprint:
                reasons.append(f"input '{ref.step}' fingerprint changed")
            if upstream.records_sha256 != ref.sha256:
                reasons.append(f"input '{ref.step}' records changed (sha256)")
            above = self.stale_reasons(upstream, memo)
            if above:
                first = above[0]
                reasons.append(first if first.startswith("upstream '") else f"upstream '{ref.step}' is STALE: {first}")
        for label, ext in state.external_files.items():
            path = self.absolutize(ext.path)
            if not path.is_file():
                reasons.append(f"external file '{label}' missing ({ext.path})")
                continue
            try:
                digest = external_digest(path, ext.view)
            except AutoSQAError as exc:
                reasons.append(f"external file '{label}' cannot be read through its view {ext.view}: {exc}")
                continue
            if digest != ext.sha256:
                part = f", the part read through {ext.view}" if ext.view else ""
                reasons.append(f"external file '{label}' changed ({ext.path}{part})")
        if state.status == STATUS_COMPLETE:
            if not self.records_path(state.step).exists():
                reasons.append(f"{RECORDS_FILE} missing")
            reasons.extend(self.output_problems(state))
        memo[state.step] = list(reasons)
        return reasons

    def unusable_reason(self, step: str) -> str | None:
        """Why the output of ``step`` cannot be read by a command (``None``: it can).

        ``"not built"`` (no sidecar), ``"its status is '<status>'"`` (not
        complete) or ``"STALE: <reasons>"`` (:meth:`stale_reasons`). Commands
        that read finished steps without being steps themselves (``data
        export``, ``datagen report``) refuse on any of these.
        """
        state = self.read_state(step)
        if state is None:
            return "not built"
        if state.status != STATUS_COMPLETE:
            return f"its status is '{state.status}'"
        reasons = self.stale_reasons(state)
        if reasons:
            return "STALE: " + "; ".join(reasons)
        return None

    def gate_problems(self, state: StepState) -> list[str]:
        """Every recorded gate of ``state`` whose measured value is above the limit the current ``run.yaml`` sets.

        A gate is re-evaluated, never fingerprinted (see ``Step.gate_keys``):
        the limit is the key's current value in ``run.yaml``, or the recorded
        package default when the key is absent. Gates without a measured value
        (read here, enforced by another step) are skipped.
        """
        problems: list[str] = []
        for key, gate in state.gates.items():
            measured = gate.get("measured")
            if measured is None:
                continue
            current = get_path(self.config.raw, key)
            if current is MISSING or current is None:
                current = gate.get("default", gate.get("limit"))
            if isinstance(current, bool) or not isinstance(current, (int, float)):
                problems.append(f"gate {key}: the current value {current!r} in run.yaml is not a number")
            elif float(measured) > float(current):
                problems.append(
                    f"gate {key}: measured {float(measured):.2%} is above the current limit {float(current):.2%} "
                    f"(the limit was {float(gate['limit']):.2%} when the step completed)"
                )
        return problems

    def output_problems(self, state: StepState) -> list[str]:
        """Every recorded output file of ``state`` that is missing or no longer has its recorded checksum."""
        problems: list[str] = []
        for label, out in state.outputs.items():
            path = self.absolutize(out.path)
            if not path.is_file():
                problems.append(f"output '{label}' missing ({out.path})")
            elif sha256_file(path) != out.sha256:
                problems.append(f"output '{label}' changed ({out.path})")
        return problems

    def status(self) -> list[StepStatus]:
        """Status of every step directory, with STALE decided by :meth:`stale_reasons`."""
        rows = []
        memo: dict[str, list[str]] = {}
        for name in self.list_steps():
            state = self.read_state(name)
            if state is None:
                rows.append(StepStatus(name, "missing", None, "", False, f"no {STEP_FILE}"))
                continue
            reasons = self.stale_reasons(state, memo)
            rows.append(
                StepStatus(
                    step=name,
                    status=state.status,
                    n_records=state.n_records,
                    fingerprint=state.fingerprint,
                    stale=bool(reasons),
                    stale_reason="; ".join(reasons) if reasons else None,
                )
            )
        return rows

    def verify(self, audio: bool = False, audio_hash_fn: Callable[[Path], str] | None = None) -> list[VerifyResult]:
        """Recompute every ``records.jsonl`` checksum and compare with the sidecars.

        Also checks that each step's recorded input checksums still match the
        upstream files, that every recorded output file is present with its
        recorded checksum, that the step is not STALE (:meth:`stale_reasons`,
        transitively) and that it still passes its gates against the current
        ``run.yaml`` (:meth:`gate_problems`). With ``audio=True``, records carrying ``audio_hash``
        and ``degraded_path`` are re-hashed through ``audio_hash_fn``
        (injected; the core never imports an audio library). Relative
        ``degraded_path`` values are resolved against the run directory.
        """
        if audio and audio_hash_fn is None:
            raise ValueError("verify(audio=True) needs an audio_hash_fn callback")
        actual_sha: dict[str, str | None] = {}
        states: dict[str, StepState | None] = {}
        for name in self.list_steps():
            states[name] = self.read_state(name)
            path = self.records_path(name)
            actual_sha[name] = sha256_file(path) if path.exists() else None

        results = []
        memo: dict[str, list[str]] = {}
        for name, state in states.items():
            problems: list[str] = []
            if state is None:
                problems.append(f"no {STEP_FILE}")
            elif state.status != STATUS_COMPLETE:
                problems.append(f"status is '{state.status}', not complete")
            else:
                if actual_sha[name] is None:
                    problems.append(f"{RECORDS_FILE} missing")
                elif actual_sha[name] != state.records_sha256:
                    problems.append(
                        f"{RECORDS_FILE} sha256 mismatch: sidecar {state.records_sha256}, on disk {actual_sha[name]}"
                    )
                else:
                    problems.extend(self._verify_records(name, state, audio, audio_hash_fn))
                own = [f"{RECORDS_FILE} missing", *self.output_problems(state)]
                problems.extend(own[1:])
                for ref in state.inputs:
                    if actual_sha.get(ref.step) != ref.sha256:
                        problems.append(
                            f"input '{ref.step}' {RECORDS_FILE} sha256 {actual_sha.get(ref.step)} differs from "
                            f"the {ref.sha256} this step was computed from"
                        )
                stale = [r for r in self.stale_reasons(state, memo) if r not in own]  # the rest is listed above
                if stale:
                    problems.append(f"STALE: {'; '.join(stale)}")
                problems.extend(self.gate_problems(state))
            results.append(VerifyResult(name, not problems, problems))
        return results

    def _verify_records(
        self, name: str, state: StepState, audio: bool, audio_hash_fn: Callable[[Path], str] | None
    ) -> list[str]:
        problems: list[str] = []
        n = 0
        for rec in self.iter_records(name):
            n += 1
            if not audio or "audio_hash" not in rec or "degraded_path" not in rec:
                continue
            path = Path(rec["degraded_path"])
            if not path.is_absolute():
                path = self.path / path
            label = rec.get("file_id", f"record #{n}")
            if not path.exists():
                problems.append(f"{label}: audio file missing: {path}")
                continue
            assert audio_hash_fn is not None
            digest = audio_hash_fn(path)
            if digest != rec["audio_hash"]:
                problems.append(f"{label}: audio_hash mismatch for {path}: record {rec['audio_hash']}, file {digest}")
        if n != state.n_records:
            problems.append(f"{RECORDS_FILE} has {n} records, sidecar says {state.n_records}")
        return problems
