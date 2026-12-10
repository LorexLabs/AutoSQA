"""Dimensions: what the dataset says about a clip, declared once in YAML.

Importing this package registers the built-in kinds (``scalar``,
``categorical``, ``event``, ``text``), the ``template`` target formatter and
the ``frame`` event parser in the registries of
:mod:`autosqa.core.registry`.

Typical use::

    from autosqa.dimensions import load_dimensions, stage_targets, build_query

    dims = load_dimensions("configs/dimensions/autosqa_1k.yaml")
    targets = stage_targets(record, dims)          # task_id -> stage-1 assistant text
    query = build_query(record, dims, data_template, task_text, examples)
"""

from __future__ import annotations

from autosqa.dimensions.describe import (
    EVENTS_NONE_TEXT,
    FEWSHOT_JOINER,
    build_fewshot_prefix,
    build_query,
    build_user_prompt,
    load_fewshot_examples,
    render_data_block,
    render_events,
    render_scales,
    render_system_prompt,
)
from autosqa.dimensions.events import FrameParser, event_fields, parse_time_range
from autosqa.dimensions.formatters import line_formatter, render_line, template_placeholders
from autosqa.dimensions.kinds import (
    CategoricalKind,
    EventKind,
    Kind,
    ScalarKind,
    TextKind,
    get_kind,
    kind_of,
    stage_targets,
    target_for,
)
from autosqa.dimensions.label_space import (
    FlatLabelSpace,
    LabelSpace,
    from_distortions,
    label_space_files_for,
    label_space_for,
)
from autosqa.dimensions.loader import dimensions_by_name, load_dimensions, parse_dimensions, read_text_block
from autosqa.dimensions.spec import DimensionSpec, MissingValue, is_missing

__all__ = [
    "EVENTS_NONE_TEXT",
    "FEWSHOT_JOINER",
    "CategoricalKind",
    "DimensionSpec",
    "EventKind",
    "FlatLabelSpace",
    "FrameParser",
    "Kind",
    "LabelSpace",
    "MissingValue",
    "ScalarKind",
    "TextKind",
    "build_fewshot_prefix",
    "build_query",
    "build_user_prompt",
    "dimensions_by_name",
    "event_fields",
    "from_distortions",
    "get_kind",
    "is_missing",
    "kind_of",
    "label_space_files_for",
    "label_space_for",
    "line_formatter",
    "load_dimensions",
    "load_fewshot_examples",
    "parse_dimensions",
    "parse_time_range",
    "read_text_block",
    "render_data_block",
    "render_events",
    "render_line",
    "render_scales",
    "render_system_prompt",
    "stage_targets",
    "target_for",
    "template_placeholders",
]
