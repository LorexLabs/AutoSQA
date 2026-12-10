"""Reading the ``describe`` section of ``run.yaml``: one sub-section per step, explicit defaults.

A step is fingerprinted by its whole configuration section, so ``describe`` is
split into one mapping per step. Editing the production backend therefore never
makes the seed descriptions stale, and writing the few-shot pick into
``run.yaml`` touches only the step that reads it::

    describe:
      prompts:    {system, task, data}             # the three texts      -> describe.seed, describe.prompts
      seed:       {backend, per_cell, ...}         #                      -> describe.seed
      fewshot:    {pick, min_words, ...}           #                      -> describe.fewshot
      examples:   {file, exclude_clips}            # the few-shot file    -> describe.prompts, describe.collect
      backend:    {use, model, ...}                # production backend   -> describe.generate, describe.regenerate
      generate:   {max_error_rate}                 #                      -> describe.generate
      collect:    {min_words, max_dropped, ...}    #                      -> describe.collect, dataset
      leak:       {ignore_tokens, numbers}         # shared leak detector -> fewshot, collect, regenerate
      regenerate: {corrective, rounds, backend}    #                      -> describe.regenerate
      audit:      {max_leak, ...}                  # thresholds of `datagen describe audit` (a command, not a step)

Every optional key and its package default is listed in the ``*_DEFAULTS``
tables below (and in ``docs/descriptions.md``); a key that is not in a table is
a :class:`~autosqa.core.errors.ConfigError`, so a typo cannot be ignored. A
required key has no default and its absence names the dotted path. Paths are
relative to the preset the run was initialised from, like every other path in
``run.yaml``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from autosqa.core.config import MISSING, ConfigError, get_path, load_yaml, set_path
from autosqa.core.io import atomic_write_text
from autosqa.core.rundir import RunDir
from autosqa.core.text import LeakDetector, build_leak_detector
from autosqa.datagen.corpus.config import resolve_run_path
from autosqa.dimensions import DimensionSpec, load_dimensions, read_text_block

__all__ = [
    "examples_path",
    "examples_uses_step",
    "AUDIT_DEFAULTS",
    "AUDIT_SECTION",
    "BACKEND_SECTION",
    "COLLECT_DEFAULTS",
    "COLLECT_SECTION",
    "EXAMPLES_DEFAULTS",
    "EXAMPLES_FILE",
    "EXAMPLES_SECTION",
    "FEWSHOT_DEFAULTS",
    "FEWSHOT_SECTION",
    "GENERATE_DEFAULTS",
    "GENERATE_SECTION",
    "LEAK_DEFAULTS",
    "LEAK_SECTION",
    "PROMPTS_SECTION",
    "REGENERATE_DEFAULTS",
    "REGENERATE_SECTION",
    "REQUIRED",
    "SEED_DEFAULTS",
    "SEED_SECTION",
    "PromptTexts",
    "dimensions_path",
    "format_ids",
    "fraction",
    "leak_detector",
    "load_prompt_texts",
    "read_section",
    "run_dimensions",
    "summary_block",
    "text_dimension",
    "update_run_yaml",
]

PROMPTS_SECTION = "describe.prompts"
SEED_SECTION = "describe.seed"
FEWSHOT_SECTION = "describe.fewshot"
EXAMPLES_SECTION = "describe.examples"
BACKEND_SECTION = "describe.backend"
GENERATE_SECTION = "describe.generate"
COLLECT_SECTION = "describe.collect"
LEAK_SECTION = "describe.leak"
REGENERATE_SECTION = "describe.regenerate"
AUDIT_SECTION = "describe.audit"

#: Marks a key without a default: it must be present.
REQUIRED: Any = object()

PROMPTS_DEFAULTS: dict[str, Any] = {"system": REQUIRED, "task": REQUIRED, "data": REQUIRED}
SEED_DEFAULTS: dict[str, Any] = {
    "backend": REQUIRED,  # {use: <LLM_BACKENDS spec>, ...the backend's parameters}
    "per_cell": REQUIRED,  # clips drawn per cell
    "spread_by": None,  # scalar dimension whose rounded value the draw is spread over (null: plain shuffle)
    "splits": None,  # restrict the candidates to these speech splits (null: every split)
    "max_error_rate": 0.0,  # fraction of failed requests tolerated
}
FEWSHOT_DEFAULTS: dict[str, Any] = {
    "pick": [],  # ids chosen by a person; empty: only the review shortlist is written
    "min_words": 80,
    "max_words": 220,
    "target_words": 150,  # the length the task text asks for; ties lean towards it
    "shortlist": 5,  # candidates shown per cell
    "one_per_cell": True,  # the pick must hold exactly one example of every cell that has seeds
}
EXAMPLES_DEFAULTS: dict[str, Any] = {
    "file": REQUIRED,  # few-shot examples JSON (hand-made or shipped), or null
    "use_step": False,  # true: the examples are the file `describe.fewshot` wrote (`describe fewshot --pick ... --use`)
    "exclude_clips": False,  # true: a clip that IS an example keeps the example's description and is not re-described
}
#: The examples file the ``describe.fewshot`` step writes into its directory.
EXAMPLES_FILE = "fewshot_examples.json"
GENERATE_DEFAULTS: dict[str, Any] = {"max_error_rate": 0.0}
COLLECT_DEFAULTS: dict[str, Any] = {
    "min_words": 25,  # shorter descriptions are dropped
    "max_words": None,  # longer descriptions are dropped (null: no upper limit)
    "repair_min_words": 60,  # a truncated description shorter than this is dropped instead of kept as a stub
    "single_paragraph": True,
    "span_tolerance": 0.15,  # seconds a stated event boundary may be off
    "max_dropped": 0.0,  # fraction of clips that may end up without a description (enforced by `dataset`)
}
LEAK_DEFAULTS: dict[str, Any] = {"ignore_tokens": [], "numbers": True}
REGENERATE_DEFAULTS: dict[str, Any] = {
    "corrective": REQUIRED,  # text file appended to the user turn of a dropped description
    "rounds": 3,
    "max_error_rate": 0.0,
    "backend": {},  # parameters that override describe.backend for the regeneration
}
AUDIT_DEFAULTS: dict[str, Any] = {
    "max_empty": 0.0,
    "max_leak": 0.0,
    "max_runon": 0.0,
    "max_unsupported_span": 0.0,
    "max_example_overlap": 0.0,  # a stated span that is an example's event, not the clip's
    "max_shape": 0.0,  # think_residue / multi_paragraph / too_short / too_long / truncated_too_short
    "overlap_ngram": 12,  # words; share of descriptions that repeat such a run of an example (reported, not gated); null: skip
}

_LIST_LIMIT = 20


def format_ids(ids: Sequence[Any], limit: int = _LIST_LIMIT) -> str:
    """``a, b, c, ... (+N more)`` for messages that list offending ids."""
    items = [str(x) for x in ids]
    if len(items) <= limit:
        return ", ".join(items)
    return ", ".join(items[:limit]) + f", ... (+{len(items) - limit} more)"


def summary_block(title: str, items: Sequence[tuple[str, Any]], notes: Sequence[str] = ()) -> str:
    """The one-block summary every step prints when it finishes (same layout as the other stages)."""
    width = max((len(k) for k, _ in items), default=0)
    lines = [f"== {title} =="]
    lines.extend(f"  {k:<{width}}  {v}" for k, v in items)
    lines.extend(f"  - {n}" for n in notes)
    return "\n".join(lines)


def read_section(run: RunDir, section: str, defaults: Mapping[str, Any], *, required: bool = True) -> dict[str, Any]:
    """The mapping at ``section`` with ``defaults`` filled in; unknown and missing required keys are errors.

    ``required=False`` lets the whole section be absent when none of its keys
    is :data:`REQUIRED` (every key then takes its default).
    """
    source = str(run.run_yaml)
    raw = get_path(run.config.raw, section)
    if raw is MISSING or raw is None:
        needed = [k for k, v in defaults.items() if v is REQUIRED]
        if required or needed:
            raise ConfigError(
                f"missing required section (keys: {', '.join(defaults)})", path=section, source=source
            )
        raw = {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"expected a mapping, got {type(raw).__name__}", path=section, source=source)
    unknown = sorted(str(k) for k in raw if k not in defaults)
    if unknown:
        raise ConfigError(f"unknown key(s) {unknown}; accepted: {sorted(defaults)}", path=section, source=source)
    out: dict[str, Any] = {}
    for key, default in defaults.items():
        if key in raw:
            out[key] = raw[key]
        elif default is REQUIRED:
            raise ConfigError("missing required key", path=f"{section}.{key}", source=source)
        else:
            out[key] = default
    return out


def fraction(value: Any, *, path: str) -> float:
    """A number in [0, 1] (a share of the records)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        raise ConfigError(f"expected a fraction in [0, 1], got {value!r}", path=path)
    return float(value)


def positive_int(value: Any, *, path: str, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise ConfigError(f"expected a {'non-negative' if allow_zero else 'positive'} integer, got {value!r}", path=path)
    return value


# -- dimensions -----------------------------------------------------------------------


def dimensions_path(run: RunDir) -> Path:
    """The dimensions file of the run (top-level ``dimensions:`` key)."""
    return resolve_run_path(run, run.config.require("dimensions", str), key="dimensions")


def run_dimensions(run: RunDir) -> list[DimensionSpec]:
    return load_dimensions(dimensions_path(run))


def text_dimension(dims: Sequence[DimensionSpec], *, source: str | None = None) -> DimensionSpec | None:
    """The stage-2 text dimension the description is stored under, or ``None`` when none is declared."""
    text_dims = [spec for spec in dims if spec.stage == 2]
    if len(text_dims) > 1:
        raise ConfigError(
            f"{len(text_dims)} stage-2 dimensions are declared ({', '.join(d.name for d in text_dims)}); "
            "the description stage writes exactly one",
            path="dimensions",
            source=source,
        )
    return text_dims[0] if text_dims else None


def require_text_dimension(run: RunDir, dims: Sequence[DimensionSpec]) -> DimensionSpec:
    spec = text_dimension(dims, source=str(dimensions_path(run)))
    if spec is None:
        raise ConfigError(
            "the dimensions declare no stage-2 text dimension, so there is nothing to describe: skip the "
            "'datagen describe' commands ('datagen dataset' then copies the extract records)",
            path="dimensions",
            source=str(dimensions_path(run)),
        )
    return spec


# -- prompt texts --------------------------------------------------------------------


@dataclass(frozen=True)
class PromptTexts:
    """The three prompt texts and the files they came from."""

    system: str
    task: str
    data: str
    paths: dict[str, Path]


def prompt_paths(run: RunDir) -> dict[str, Path]:
    cfg = read_section(run, PROMPTS_SECTION, PROMPTS_DEFAULTS)
    return {key: resolve_run_path(run, cfg[key], key=f"{PROMPTS_SECTION}.{key}") for key in ("system", "task", "data")}


def load_prompt_texts(run: RunDir) -> PromptTexts:
    paths = prompt_paths(run)
    texts = {}
    for key, path in paths.items():
        try:
            texts[key] = read_text_block(path)
        except OSError as exc:
            raise ConfigError(f"cannot read prompt file {path}: {exc.strerror or exc}", path=f"{PROMPTS_SECTION}.{key}") from exc
        if not texts[key].strip():
            raise ConfigError(f"prompt file {path} is empty", path=f"{PROMPTS_SECTION}.{key}")
    return PromptTexts(system=texts["system"], task=texts["task"], data=texts["data"], paths=paths)


def examples_uses_step(run: RunDir) -> bool:
    """Whether the few-shot examples come from the ``describe.fewshot`` step (``describe.examples.use_step``).

    ``use_step: true`` and a ``file`` together are a :class:`ConfigError`: the
    examples have exactly one origin. The steps that read the examples then
    take ``describe.fewshot`` as an input step, so a re-pick makes them stale
    through the graph and the run stays relocatable (no path into the run
    directory is ever written to ``run.yaml``).
    """
    cfg = read_section(run, EXAMPLES_SECTION, EXAMPLES_DEFAULTS)
    if not isinstance(cfg["use_step"], bool):
        raise ConfigError(f"expected true or false, got {cfg['use_step']!r}", path=f"{EXAMPLES_SECTION}.use_step")
    if cfg["use_step"] and cfg["file"] is not None:
        raise ConfigError(
            "use_step: true takes the examples from the describe.fewshot step; set file: null (or use_step: false to read the file)",
            path=f"{EXAMPLES_SECTION}.file",
            source=str(run.run_yaml),
        )
    return cfg["use_step"]


def examples_path(run: RunDir) -> Path | None:
    """The few-shot examples file: ``describe.examples.file``, the ``describe.fewshot`` step's file with ``use_step``, or ``None`` (zero-shot)."""
    if examples_uses_step(run):
        return run.step_dir("describe.fewshot") / EXAMPLES_FILE
    cfg = read_section(run, EXAMPLES_SECTION, EXAMPLES_DEFAULTS)
    if cfg["file"] is None:
        return None
    return resolve_run_path(run, cfg["file"], key=f"{EXAMPLES_SECTION}.file")


# -- leak detector -------------------------------------------------------------------


def leak_detector(run: RunDir, dims: Sequence[DimensionSpec]) -> LeakDetector:
    cfg = read_section(run, LEAK_SECTION, LEAK_DEFAULTS, required=False)
    stage1 = [spec for spec in dims if spec.stage == 1]
    return build_leak_detector(
        stage1,
        ignore_tokens=cfg["ignore_tokens"],
        numbers=cfg["numbers"],
        where=LEAK_SECTION,
    )


# -- editing run.yaml from a command -----------------------------------------------


def update_run_yaml(run: RunDir, changes: Mapping[str, Any]) -> None:
    """Set dotted keys in ``run.yaml`` (keeps the leading comment header, rewrites the rest) and reload it."""
    path = run.run_yaml
    text = path.read_text(encoding="utf-8")
    header = "".join(re.findall(r"\A(?:#[^\n]*\n)+", text))
    data = load_yaml(path)
    for key, value in changes.items():
        set_path(data, key, value)
    atomic_write_text(path, header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    run.reload_config()
