"""Load dimension declarations from YAML.

The file is a list; its order is the stage-1 task order and the order of the
``{scales}`` list in the describer's system prompt. Each entry is a mapping
with the fields of :class:`~autosqa.dimensions.spec.DimensionSpec`; the user
question is given inline as ``question`` or in a file named by
``question_file`` (relative to the YAML file). Every error is a
:class:`~autosqa.core.errors.ConfigError` carrying the dotted path of the
offending key, ``dimensions[3].params.range``, and the file it came from.

Text files
----------
:func:`read_text_block` reads a prompt or question file and strips exactly one
trailing newline. The shipped prompt files end with a newline, as text files
should, but that newline is not part of the prompt. A file that needs to end
with a newline writes two.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from autosqa.core.config import safe_load_strict
from autosqa.core.errors import ConfigError, RegistryError
from autosqa.dimensions.kinds import Kind, get_kind
from autosqa.dimensions.spec import QC_KEYS, QC_THRESHOLD_KEYS, DimensionSpec

__all__ = ["DIMENSION_KEYS", "dimensions_by_name", "load_dimensions", "parse_dimensions", "read_text_block"]

DIMENSION_KEYS = frozenset(
    {"name", "kind", "source", "task_id", "question", "question_file", "stage", "params", "eval", "qc", "display", "probe"}
)
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$")
_SOURCE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*\.[A-Za-z_][A-Za-z0-9_\-]*$")


def read_text_block(path: str | os.PathLike[str]) -> str:
    """The file's text with exactly one trailing newline removed (see the module docstring)."""
    text = Path(path).read_text(encoding="utf-8")
    return text[:-1] if text.endswith("\n") else text


def load_dimensions(path: str | os.PathLike[str]) -> list[DimensionSpec]:
    """Read and validate the dimensions YAML at ``path``, in declaration order."""
    path = Path(path)
    try:
        data = safe_load_strict(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"dimensions file not found: {path}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"dimensions file is not valid YAML: {exc}", source=str(path)) from exc
    return parse_dimensions(data, base_dir=path.parent, source=str(path))


def parse_dimensions(
    data: Any,
    *,
    base_dir: str | os.PathLike[str] | None = None,
    source: str | None = None,
) -> list[DimensionSpec]:
    """Validate an already-parsed YAML document (a list of mappings)."""
    if not isinstance(data, list) or not data:
        raise ConfigError("expected a non-empty list of dimension declarations", path="dimensions", source=source)
    dims: list[DimensionSpec] = []
    seen_names: dict[str, int] = {}
    seen_tasks: dict[str, int] = {}
    for i, item in enumerate(data):
        where = f"dimensions[{i}]"
        spec = _parse_item(item, where, base_dir, source)
        if spec.name in seen_names:
            raise ConfigError(
                f"dimension name '{spec.name}' is also used by dimensions[{seen_names[spec.name]}]",
                path=f"{where}.name",
                source=source,
            )
        if spec.task_id in seen_tasks:
            raise ConfigError(
                f"task_id '{spec.task_id}' is also used by dimensions[{seen_tasks[spec.task_id]}]",
                path=f"{where}.task_id",
                source=source,
            )
        seen_names[spec.name] = i
        seen_tasks[spec.task_id] = i
        kind = spec.resolved[("kind", spec.kind)]
        try:
            kind.validate(spec)
            resolved = {("kind", spec.kind): kind, **kind.resolve(spec)}
        except ConfigError as exc:
            message = getattr(exc, "message", None) or _bare_message(exc)
            sub = f"{where}.{exc.path}" if exc.path else where
            raise ConfigError(message, path=sub, source=source) from None
        dims.append(replace(spec, resolved=resolved))
    return dims


def dimensions_by_name(dims: Sequence[DimensionSpec]) -> dict[str, DimensionSpec]:
    """``name -> spec`` in declaration order."""
    return {spec.name: spec for spec in dims}


# -- internals -----------------------------------------------------------------------


def _parse_item(item: Any, where: str, base_dir: str | os.PathLike[str] | None, source: str | None) -> DimensionSpec:
    def fail(message: str, key: str | None = None) -> ConfigError:
        return ConfigError(message, path=f"{where}.{key}" if key else where, source=source)

    if not isinstance(item, Mapping):
        raise fail("each dimension must be a mapping")
    unknown = sorted(set(item) - DIMENSION_KEYS)
    if unknown:
        raise fail(f"unknown keys {unknown}; allowed: {sorted(DIMENSION_KEYS)}")
    for key in ("name", "kind", "task_id"):
        if key not in item:
            raise fail(f"'{key}' is required", key)

    name = item["name"]
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise fail(f"name must be an identifier (letters, digits, underscore), got {name!r}", "name")

    kind_spec = item["kind"]
    if not isinstance(kind_spec, str) or not kind_spec.strip():
        raise fail(
            f"kind must be a registry spec (a registered name, 'pkg.mod:Class' or './file.py:Class'), got {kind_spec!r}",
            "kind",
        )
    try:
        kind = get_kind(kind_spec)
    except RegistryError as exc:
        raise fail(f"kind {kind_spec!r} cannot be resolved: {exc}", "kind") from None
    if not isinstance(kind, Kind) and not callable(getattr(kind, "validate", None)):
        raise fail(f"kind {kind_spec!r} resolved to {kind!r}, which is not a dimension kind", "kind")

    task_id = item["task_id"]
    if not isinstance(task_id, str) or not _TASK_ID_RE.match(task_id):
        raise fail(f"task_id must be a non-empty token without whitespace, got {task_id!r}", "task_id")

    source_ref = item.get("source")
    if source_ref is not None and (not isinstance(source_ref, str) or not _SOURCE_RE.match(source_ref)):
        raise fail(f"source must be '<producer>.<field>' such as nisqa.mos, got {source_ref!r}", "source")

    has_q, has_qf = "question" in item, "question_file" in item
    if has_q == has_qf:
        raise fail("exactly one of 'question' or 'question_file' is required")
    if has_q:
        question = item["question"]
        if not isinstance(question, str) or not question.strip():
            raise fail("question must be a non-empty string", "question")
    else:
        qf = item["question_file"]
        if not isinstance(qf, str) or not qf:
            raise fail("question_file must be a path", "question_file")
        qpath = Path(qf)
        if not qpath.is_absolute() and base_dir is not None:
            qpath = Path(base_dir) / qpath
        try:
            question = read_text_block(qpath)
        except OSError as exc:
            raise fail(f"cannot read question_file {qf!r}: {exc}", "question_file") from None
        if not question.strip():
            raise fail(f"question_file {qf!r} is empty", "question_file")

    stage = item.get("stage", 1)
    if isinstance(stage, bool) or not isinstance(stage, int) or stage not in (1, 2):
        raise fail(f"stage must be 1 or 2, got {stage!r}", "stage")

    sections: dict[str, dict[str, Any]] = {}
    for key in ("params", "eval", "qc"):
        value = item.get(key) or {}
        if not isinstance(value, Mapping):
            raise fail(f"{key} must be a mapping", key)
        sections[key] = dict(value)

    _check_qc(sections["qc"], fail)

    display = item.get("display")
    if display is not None and (not isinstance(display, str) or not display.strip()):
        raise fail("display must be a non-empty string", "display")

    probe = item.get("probe")
    if probe is not None:
        if not isinstance(probe, str) or not probe.strip():
            raise fail("probe must be a non-empty regular expression", "probe")
        try:
            re.compile(probe)
        except re.error as exc:
            raise fail(f"probe is not a valid regular expression: {exc}", "probe") from None

    return DimensionSpec(
        name=name,
        kind=kind_spec,
        source=source_ref,
        task_id=task_id,
        question=question,
        stage=stage,
        params=sections["params"],
        eval=sections["eval"],
        qc=sections["qc"],
        display=display,
        probe=probe,
        resolved={("kind", kind_spec): kind},
    )


def _check_qc(qc: Mapping[str, Any], fail: Any) -> None:
    """Shape of a declaration's ``qc:`` block (what it means is ``autosqa datagen label qc``'s business)."""
    unknown = sorted(set(qc) - QC_KEYS)
    if unknown:
        raise fail(f"unknown qc keys {unknown}; allowed: {sorted(QC_KEYS)}", "qc")
    when = qc.get("expect_lower_when")
    if when is not None:
        types = [when] if isinstance(when, str) else when
        if not isinstance(types, list) or not types or not all(isinstance(t, str) and t.strip() for t in types) or len(set(types)) != len(types):
            raise fail(
                f"expect_lower_when must be an event type or a list of distinct event types (Noise, [Noise, Distortion]), got {when!r}",
                "qc.expect_lower_when",
            )
    for key in sorted(QC_THRESHOLD_KEYS & set(qc)):
        value = qc[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise fail(f"{key} must be a fraction in [0, 1], got {value!r}", f"qc.{key}")


def _bare_message(exc: ConfigError) -> str:
    """The message of a ConfigError without the ``(path)`` suffix it renders."""
    text = str(exc)
    where = " at ".join(p for p in (exc.source, exc.path) if p)
    suffix = f" ({where})"
    return text[: -len(suffix)] if where and text.endswith(suffix) else text
