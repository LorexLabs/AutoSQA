"""The describer's prompt, assembled from the dimension declarations.

The describer (the LLM that writes the long description) sees a system prompt,
a few worked examples and, for the clip at hand, a ``[Data]`` block followed by
the task text. All three texts are files under ``configs/prompts/`` and are
read with :func:`~autosqa.dimensions.loader.read_text_block`.

``[Data]`` block
    A text template (``describe_data.txt``) rendered with :meth:`str.format_map`
    over ``{<dimension name>: kind.describe_value(value)}`` plus ``{events}``,
    the events of the record in record order, one line each, rendered by the
    event dimension whose ``event_type`` matches the event's ``type``. A
    dimension that the template does not mention is simply not shown; a
    placeholder that names no dimension is a configuration error.

System prompt
    Shipped verbatim. When it contains ``{scales}``, that placeholder is
    replaced with a numbered list of the scalar dimensions' ``scale``
    sentences in declaration order.

Few-shot prefix and query
    The examples are ``{id, record, description}`` objects; each becomes an
    ``Input:`` ``[Data]`` block and its ``Output:``. :func:`build_query` joins
    the prefix and the sample's own prompt.
"""

from __future__ import annotations

import json
import os
import string
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, ContractError
from autosqa.dimensions.kinds import EventKind, kind_of
from autosqa.dimensions.spec import DimensionSpec

__all__ = [
    "EVENTS_NONE_TEXT",
    "FEWSHOT_JOINER",
    "build_fewshot_prefix",
    "build_query",
    "build_user_prompt",
    "load_fewshot_examples",
    "render_data_block",
    "render_events",
    "render_scales",
    "render_system_prompt",
]

#: The ``{events}`` text of a clip without any event.
EVENTS_NONE_TEXT = "  (none - clean speech, no injected events)"
#: Joins the few-shot prefix and the sample's own prompt.
FEWSHOT_JOINER = "\n\nNow label the following sample:\n"
#: Placeholder of the system prompt that receives the scale list.
SCALES_PLACEHOLDER = "{scales}"

_FORMATTER = string.Formatter()


def render_events(
    record: Mapping[str, Any],
    dims: Sequence[DimensionSpec],
    *,
    events_none: str = EVENTS_NONE_TEXT,
) -> str:
    """The ``{events}`` block: one line per event in record order, or ``events_none``."""
    by_type: dict[str, tuple[EventKind, DimensionSpec]] = {}
    for spec in dims:
        kind = kind_of(spec)
        if isinstance(kind, EventKind):
            by_type[kind.event_type(spec)] = (kind, spec)

    if "events" in record:
        events = list(record.get("events") or [])
    else:  # per-dimension lists: declaration order is the only order there is
        events = [ev for kind, spec in by_type.values() for ev in kind.select_events(record, spec)]
    if not events:
        return events_none

    lines = []
    for ev in events:
        etype = ev.get("type") if isinstance(ev, Mapping) else None
        if etype not in by_type:
            raise ContractError(
                f"event type {etype!r} has no event dimension (declared event types: {sorted(by_type)})"
            )
        kind, spec = by_type[etype]
        lines.append(kind.describe_event(ev, spec))
    return "\n".join(lines)


def render_data_block(
    record: Mapping[str, Any],
    dims: Sequence[DimensionSpec],
    template_text: str,
    *,
    events_none: str = EVENTS_NONE_TEXT,
) -> str:
    """Render the ``[Data]`` template for ``record``."""
    by_name = {spec.name: spec for spec in dims}
    values: dict[str, str] = {}
    try:
        parsed = list(_FORMATTER.parse(template_text))
    except ValueError as exc:
        raise ConfigError(f"data template is malformed: {exc}") from exc
    for _literal, field_name, format_spec, _conversion in parsed:
        if field_name is None or field_name in values:
            continue
        if field_name == "events":
            values["events"] = render_events(record, dims, events_none=events_none)
            continue
        spec = by_name.get(field_name)
        if spec is None:
            raise ConfigError(
                f"unknown placeholder '{{{field_name}}}' in the data template; "
                f"known: events, {', '.join(by_name)}"
            )
        kind = kind_of(spec)
        values[field_name] = kind.describe_value(kind.value_of(record, spec), spec)
        if format_spec:
            raise ConfigError(
                f"placeholder '{{{field_name}:{format_spec}}}' in the data template carries a format spec; "
                "values are already text, format them in the dimension's params instead"
            )
    return template_text.format_map(values)


def build_user_prompt(
    record: Mapping[str, Any],
    dims: Sequence[DimensionSpec],
    data_template: str,
    task_text: str,
) -> str:
    """``[Data]`` block, task text and the ``Output:`` cue of one sample."""
    return f"{render_data_block(record, dims, data_template)}\n\n{task_text}\n\nOutput:"


def build_fewshot_prefix(
    examples: Sequence[Mapping[str, Any]],
    dims: Sequence[DimensionSpec],
    data_template: str,
) -> str:
    """The worked examples, each as its ``[Data]`` block and description.

    Examples carry only the ``[Data]`` block and the output; the task text
    appears once, in the sample's own prompt.
    """
    parts: list[str] = []
    for i, ex in enumerate(examples, 1):
        parts.append(f"--- Example {i} ---")
        parts.append("Input:")
        parts.append(render_data_block(ex["record"], dims, data_template))
        parts.append("\nOutput:")
        parts.append(ex["description"])
        parts.append("--- End of Example ---\n")
    return "\n".join(parts)


def build_query(
    record: Mapping[str, Any],
    dims: Sequence[DimensionSpec],
    data_template: str,
    task_text: str,
    examples: Sequence[Mapping[str, Any]] = (),
) -> str:
    """The full user turn sent to the describer: few-shot prefix (if any) and the sample's prompt."""
    prompt = build_user_prompt(record, dims, data_template, task_text)
    if not examples:
        return prompt
    return build_fewshot_prefix(examples, dims, data_template) + FEWSHOT_JOINER + prompt


def render_scales(dims: Sequence[DimensionSpec]) -> str:
    """Numbered ``(i) <label>: <scale>`` lines for every dimension that declares a scale."""
    lines = []
    for spec in dims:
        scale = spec.params.get("scale")
        if scale:
            lines.append(f"({len(lines) + 1}) {spec.label}: {scale}")
    return "\n".join(lines)


def render_system_prompt(text: str, dims: Sequence[DimensionSpec]) -> str:
    """``text`` with ``{scales}`` replaced by :func:`render_scales`; unchanged otherwise."""
    if SCALES_PLACEHOLDER not in text:
        return text
    return text.replace(SCALES_PLACEHOLDER, render_scales(dims))


def load_fewshot_examples(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read the examples file: a JSON list of ``{id, record, description}``."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read few-shot examples: {exc}", source=str(path)) from exc
    if not isinstance(data, list):
        raise ConfigError("few-shot examples must be a JSON list", source=str(path))
    for i, ex in enumerate(data):
        if not isinstance(ex, Mapping) or not {"id", "record", "description"} <= set(ex):
            raise ConfigError(
                f"few-shot example {i} must be an object with id, record and description",
                path=f"[{i}]",
                source=str(path),
            )
        if not isinstance(ex["record"], Mapping) or not isinstance(ex["description"], str):
            raise ConfigError(f"few-shot example {i}: record must be an object and description a string", path=f"[{i}]", source=str(path))
    return [dict(ex) for ex in data]
