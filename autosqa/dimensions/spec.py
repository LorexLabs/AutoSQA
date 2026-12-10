"""The data model of a dimension declaration and the notion of a missing value.

A *dimension* is one thing the dataset says about a clip: a NISQA score, the
speaker's gender, the list of injected noise events, the long description. Each
is declared once, in YAML (see :mod:`autosqa.dimensions.loader`), and that single
declaration drives every stage that touches the value: the training row of the
stage-1 chat data, the ``[Data]`` block shown to the describer, the extraction
schema used for faithfulness scoring and the evaluation parser.

The declaration is data; the behaviour lives in a *kind*
(:mod:`autosqa.dimensions.kinds`). This module holds only the declaration and the
two things every kind agrees on: which values count as missing and the error
raised when a required value is missing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from autosqa.core.errors import AutoSQAError

__all__ = ["QC_KEYS", "QC_THRESHOLD_KEYS", "DimensionSpec", "MissingValue", "is_missing"]

#: Thresholds of ``autosqa datagen label qc`` (top-level ``qc:`` section of ``run.yaml``) that a dimension
#: may override for itself under its own ``qc:`` key. All are fractions.
QC_THRESHOLD_KEYS = frozenset(
    {"max_out_of_range", "flat_sd_frac", "max_top_value_share", "max_pinned_share", "min_gap_frac"}
)
#: Every key a dimension declaration may put under ``qc:``.
QC_KEYS = QC_THRESHOLD_KEYS | {"expect_lower_when"}


def is_missing(value: Any) -> bool:
    """True for ``None``, an empty or whitespace-only string, and a float NaN.

    This is the one definition of "missing" used by every kind, by the event-line
    template engine (a placeholder whose value is missing raises
    :class:`MissingValue`) and by the data builder when it counts substitutions
    against ``--max-missing``. Zero, ``False`` and an empty list are values, not gaps.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, float):
        return math.isnan(value)
    return False


class MissingValue(AutoSQAError):
    """A required value is missing where a kind needed one.

    A neutral default (``"3.0"`` for a score, ``"0.00"`` for STOI, ``"Unspecified
    voice."`` for gender) would be indistinguishable from a real value in the
    written dataset. Kinds raise this instead, and the caller decides: count it, skip the row, or fail
    the build once the rate exceeds ``--max-missing``.
    """

    def __init__(self, what: str, detail: str = ""):
        self.what = what
        self.detail = detail
        msg = f"missing value for '{what}'"
        super().__init__(f"{msg}: {detail}" if detail else msg)


@dataclass(frozen=True)
class DimensionSpec:
    """One dimension as declared in the dimensions YAML.

    ``name``
        The record field the value lives in (``overall``, ``stoi``, ``gender``,
        ``noise_event``, ``description``). Event dimensions may also read the
        record's shared ``events`` list, selecting the events of their own type.
    ``kind``
        Registry spec resolved through ``autosqa.core.registry.KINDS``: a
        registered name (``scalar``, ``categorical``, ``event``, ``text``), a
        ``pkg.mod:Class`` or a ``./file.py:Class``.
    ``source``
        ``"<producer>.<field>"`` naming the labeler (or manifest column, or
        injector) that produces the value, for example ``nisqa.mos`` or
        ``manifest.gender``; ``None`` for stage-2 text written by the describer.
    ``task_id``
        Suffix of the training-row id (``<clip id>_<task_id>``). Unique.
    ``question``
        The user turn of the stage-1 / stage-2 chat row.
    ``stage``
        1 for per-dimension supervision, 2 for the long description.
    ``params``
        Kind-specific parameters, validated by the kind.
    ``eval``
        Kind-specific evaluation parameters; their keys are validated by the kind.
    ``qc``
        What ``autosqa datagen label qc`` should know about this dimension
        (keys: :data:`QC_KEYS`): ``expect_lower_when`` -- an event type or a list
        of them (``Noise``, ``[Noise, Distortion]``): clips carrying such an
        event must score lower on average than clips without one -- and
        per-dimension overrides of the check's thresholds
        (:data:`QC_THRESHOLD_KEYS`, e.g. ``max_pinned_share``).
    ``display``
        Optional human label used in rendered prompts and documentation.
    ``probe``
        Optional regular expression (case-insensitive) that tells whether a description
        talks about this dimension, e.g. ``"loud|volume|quiet"``. Used only to rank the
        few-shot candidates by how many dimensions they cover (``describe.fewshot``).
    ``resolved``
        Registry objects the declaration resolved to at load time, keyed by
        ``(registry, spec string)``: ``("kind", "scalar")`` maps to the kind
        instance, ``("formatter", "template")`` to an event dimension's target
        formatter. Filled by the loader so that no registry lookup (and no
        plugin-file import) happens per record; ignored by equality. The kind
        helpers fall back to the registries for keys that are absent, so a
        spec built by hand, or copied with different ``params``, still works.
    """

    name: str
    kind: str
    source: str | None
    task_id: str
    question: str
    stage: int = 1
    params: dict[str, Any] = field(default_factory=dict)
    eval: dict[str, Any] = field(default_factory=dict)
    qc: dict[str, Any] = field(default_factory=dict)
    display: str | None = None
    probe: str | None = None
    resolved: dict[tuple[str, str], Any] = field(default_factory=dict, compare=False, repr=False)

    def __hash__(self) -> int:  # the dict fields make the generated hash unusable
        return hash((self.name, self.task_id))

    @property
    def label(self) -> str:
        """``display`` when given, else ``name``."""
        return self.display or self.name

    @property
    def producer(self) -> str | None:
        """The part of ``source`` before the dot (``nisqa`` in ``nisqa.mos``)."""
        return self.source.split(".", 1)[0] if self.source else None

    @property
    def source_field(self) -> str | None:
        """The part of ``source`` after the dot (``mos`` in ``nisqa.mos``)."""
        return self.source.split(".", 1)[1] if self.source else None
