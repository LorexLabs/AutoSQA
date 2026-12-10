"""Run the labelers a run declares: resolve ``use`` through the registry, instantiate, run each.

Used by ``autosqa datagen label run`` on the injector output (``on="degraded"``)
and by the clean-corpus flow of the filtering stage (``on="clean"``, one
instance per corpus, named ``label.<id>@<CODE>``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.config import MISSING, ConfigError
from autosqa.core.registry import LABELERS
from autosqa.core.rundir import RunDir, StepState
from autosqa.datagen.labeling.base import (
    BASE_KEYS,
    NON_LABELER_PRODUCERS,
    ON_MODES,
    Labeler,
    check_provides,
    format_ids,
    labeler_provides,
)
from autosqa.dimensions.spec import DimensionSpec, is_missing

__all__ = [
    "instantiate_labeler",
    "labeler_check_for_run",
    "labeler_classes_from_run",
    "labeler_configs_from_run",
    "labeler_problems",
    "run_labelers",
]

_LIST_EXAMPLE = "labelers:\n  distillmos: {use: distillmos, batching: per_clip}\n  stoi: {use: stoi, workers: 8}"


def labeler_configs_from_run(run: RunDir, only: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """The ``labelers:`` mapping of ``run.yaml`` as ``[{"id", "use", ...params}]`` in declaration order.

    ``use`` defaults to the id. ``only`` keeps the named ids (an unknown id is a
    :class:`~autosqa.core.errors.ConfigError`). A list-shaped ``labelers:`` is
    refused with the mapping form spelled out: a list entry has no dotted path,
    so ``autosqa run status`` could not re-hash its configuration.
    """
    source = str(run.run_yaml)
    raw = run.config.get("labelers", MISSING)
    if raw is MISSING or raw is None:
        raise ConfigError("no labelers configured; add a 'labelers:' mapping, e.g.\n" + _LIST_EXAMPLE, path="labelers", source=source)
    if isinstance(raw, list):
        raise ConfigError(
            "labelers must be a mapping keyed by instance id, not a list (a list entry cannot be addressed by "
            "'autosqa run status'); write for example\n" + _LIST_EXAMPLE,
            path="labelers",
            source=source,
        )
    if not isinstance(raw, Mapping) or not raw:
        raise ConfigError("labelers must be a non-empty mapping keyed by instance id", path="labelers", source=source)
    configs: list[dict[str, Any]] = []
    for iid, entry in raw.items():
        if not isinstance(iid, str) or not iid or "@" in iid:
            raise ConfigError(f"labeler instance id {iid!r} must be a plain name without '@'", path="labelers", source=source)
        if entry is None:
            entry = {}
        if not isinstance(entry, Mapping):
            raise ConfigError(
                f"expected a mapping of parameters (use {{}} for none), got {type(entry).__name__}",
                path=f"labelers.{iid}",
                source=source,
            )
        use = entry.get("use", iid)
        if not isinstance(use, str) or not use:
            raise ConfigError("use must be a registry spec string", path=f"labelers.{iid}.use", source=source)
        configs.append({"id": iid, "use": use, **{k: v for k, v in entry.items() if k != "use"}})
    if only is not None:
        known = [c["id"] for c in configs]
        unknown = [x for x in only if x not in known]
        if unknown:
            raise ConfigError(f"unknown labeler id(s) {unknown}; configured: {known}", path="labelers", source=source)
        configs = [c for c in configs if c["id"] in set(only)]
    return configs


def instantiate_labeler(
    run: RunDir,
    cfg: Mapping[str, Any],
    *,
    on: str = "degraded",
    inputs: Sequence[str] | None = None,
    audio_root: str | Path | None = None,
    instance_suffix: str = "",
) -> Labeler:
    """Resolve ``cfg["use"]`` through ``LABELERS`` (three spellings) and construct the step.

    The instance id is ``cfg["id"] + instance_suffix`` (``"@<CODE>"`` for a
    clean-corpus run); the configuration section is always ``labelers.<id>``.
    """
    if "id" not in cfg or "use" not in cfg:
        raise ConfigError("a labeler config needs 'id' and 'use'", path="labelers")
    cls = LABELERS.get(cfg["use"])
    if not (isinstance(cls, type) and issubclass(cls, Labeler)):
        raise ConfigError(
            f"labeler '{cfg['id']}': use: {cfg['use']} resolves to {cls!r}, which is not a Labeler subclass",
            path=f"labelers.{cfg['id']}.use",
            source=str(run.run_yaml),
        )
    return cls(
        run,
        instance_id=f"{cfg['id']}{instance_suffix}",
        inputs=inputs,
        config_section=f"labelers.{cfg['id']}",
        on=on,
        audio_root=audio_root,
    )


def run_labelers(
    run: RunDir,
    labeler_cfgs: Sequence[Mapping[str, Any]],
    *,
    on: str = "degraded",
    device: str | None = None,
    fresh: bool = False,
    max_error_rate: float | None = None,
    inputs: Sequence[str] | None = None,
    audio_root: str | Path | None = None,
    instance_suffix: str = "",
    resume_only: bool = False,
) -> list[StepState]:
    """Instantiate every labeler first (so configuration errors surface before any model loads), then run each.

    ``max_error_rate`` overrides the configured threshold for this invocation
    only (it is not part of the fingerprint). Returns the sidecar states in order.
    """
    if on not in ON_MODES:
        raise ConfigError(f"on must be one of {ON_MODES}, got {on!r}")
    steps = [
        instantiate_labeler(run, cfg, on=on, inputs=inputs, audio_root=audio_root, instance_suffix=instance_suffix)
        for cfg in labeler_cfgs
    ]
    states = []
    for step in steps:
        step.max_error_rate_override = max_error_rate
        states.append(step.run(fresh=fresh, device=device, resume_only=resume_only))
    return states


# -- preflight: dimensions against the configured labelers ---------------------------------------


def labeler_classes_from_run(run: RunDir) -> dict[str, tuple[type[Labeler], dict[str, Any]]]:
    """``{instance id: (labeler class, its parameters)}`` for every entry of ``labelers:``; nothing is instantiated."""
    out: dict[str, tuple[type[Labeler], dict[str, Any]]] = {}
    for cfg in labeler_configs_from_run(run):
        cls = LABELERS.get(cfg["use"])
        if not (isinstance(cls, type) and issubclass(cls, Labeler)):
            raise ConfigError(
                f"use: {cfg['use']} resolves to {cls!r}, which is not a Labeler subclass",
                path=f"labelers.{cfg['id']}.use",
                source=str(run.run_yaml),
            )
        out[cfg["id"]] = (cls, {k: v for k, v in cfg.items() if k not in ("id", "use")})
    return out


def labeler_problems(run: RunDir, dims: Sequence[DimensionSpec], manifests: Sequence[Any] | None = None) -> list[str]:
    """Everything that would stop the labelers from filling ``dims``, as messages (empty: nothing).

    For every dimension whose ``source`` is ``<labeler id>.<field>``:

    * the id is configured under ``labelers:`` and provides the field with the
      dimension's kind (:func:`~autosqa.datagen.labeling.base.check_provides`;
      what an entry provides is ``provides_for(params)`` of its class, so a
      labeler whose fields come from its configuration is checked too);
    * a labeler that declares the labels it can emit (``emitted_labels(params)``,
      e.g. the values of a classifier's ``label_map``) emits only labels of a
      dimension that has a closed ``labels`` list;
    * its ``requires`` can be met on the injector output: ``audio:degraded`` and
      ``audio:clean`` always are (the injector writes one and keeps the path of
      the other); a ``manifest:<column>`` must hold a value for every clip of
      every manifest in ``manifests`` (skipped when none are given).
    """
    needed = [d for d in dims if d.source is not None and d.producer not in NON_LABELER_PRODUCERS]
    if not needed:
        return []
    if is_missing(run.config.get("labelers")) or not run.config.get("labelers"):
        names = ", ".join(f"'{d.name}' <- {d.source}" for d in needed)
        return [f"no labelers are configured (run.yaml has no 'labelers:' mapping), but these dimensions read one: {names}"]
    classes = labeler_classes_from_run(run)
    source = str(run.run_yaml)
    provided = {
        iid: labeler_provides(cls, {k: v for k, v in params.items() if k not in BASE_KEYS}, section=f"labelers.{iid}", source=source)
        for iid, (cls, params) in classes.items()
    }
    problems = check_provides(provided, dims)
    for iid in dict.fromkeys(str(d.producer) for d in needed):
        if iid not in classes:
            continue
        cls, params = classes[iid]
        emitted = getattr(cls, "emitted_labels", None)
        labels = emitted(params) if callable(emitted) else None
        if labels is not None:
            for spec in needed:
                declared = spec.params.get("labels")
                if spec.producer == iid and provided[iid].get(str(spec.source_field)) == "categorical" and isinstance(declared, list):
                    stray = [label for label in labels if label not in declared]
                    if stray:
                        problems.append(
                            f"dimension '{spec.name}': labeler '{iid}' can emit label(s) {stray} that are not among the "
                            f"dimension's labels {declared} (check labelers.{iid}.label_map)"
                        )
        for req in sorted(cls.requires):
            if not req.startswith("manifest:") or manifests is None:
                continue
            col = req.split(":", 1)[1]
            for manifest in manifests:
                lacking = [c.file_id for c in manifest.clips if is_missing(c.meta.get(col))]
                if lacking:
                    problems.append(
                        f"labeler '{iid}' requires manifest column '{col}', which {len(lacking)} clip(s) of "
                        f"{manifest.code} lack: {format_ids(lacking)}"
                    )
    return problems


def labeler_check_for_run(run: RunDir):
    """The ``labeler_check`` callback of :func:`autosqa.datagen.corpus.check.check_run` for ``run``."""

    def check(dims: Sequence[DimensionSpec], manifests: Sequence[Any]) -> list[str]:
        from autosqa.datagen.labeling.extract import inject_source_problems

        stage1 = [d for d in dims if d.stage == 1]
        return [*labeler_problems(run, stage1, manifests), *inject_source_problems(stage1)]

    return check
