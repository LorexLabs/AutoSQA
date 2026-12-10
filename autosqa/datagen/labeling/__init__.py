"""Labelers: expert models that add fields to records, one resumable step per labeler instance.

See ``docs/labelers.md`` for the user guide (how to add one in fifteen lines,
the YAML keys, how filtering reuses labelers on the clean corpus) and
:mod:`autosqa.datagen.labeling.base` for the protocol. The ``extract`` step
(:mod:`autosqa.datagen.labeling.extract`) joins the label steps with the
injector's records into one record per clip (``docs/dataset_records.md``), and
:mod:`autosqa.datagen.labeling.qc` checks the result.
"""

from __future__ import annotations

from autosqa.datagen.labeling.base import (
    DEFAULT_DEGRADED_STEP,
    ERROR_FIELD,
    BulkLabeler,
    ClipFailure,
    ClipRef,
    Labeler,
    LabelError,
    PerClipLabeler,
    check_provides,
    labeler_provides,
    labeler_step_name,
)
from autosqa.datagen.labeling.extract import Extract
from autosqa.datagen.labeling.qc import QcReport, check_records, run_qc
from autosqa.datagen.labeling.runner import (
    instantiate_labeler,
    labeler_check_for_run,
    labeler_configs_from_run,
    labeler_problems,
    run_labelers,
)

__all__ = [
    "DEFAULT_DEGRADED_STEP",
    "ERROR_FIELD",
    "BulkLabeler",
    "ClipFailure",
    "ClipRef",
    "Extract",
    "LabelError",
    "Labeler",
    "PerClipLabeler",
    "QcReport",
    "check_provides",
    "labeler_provides",
    "check_records",
    "instantiate_labeler",
    "labeler_check_for_run",
    "labeler_configs_from_run",
    "labeler_problems",
    "labeler_step_name",
    "run_labelers",
    "run_qc",
]
