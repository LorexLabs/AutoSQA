"""Views of a dimensions file: what the generation steps read, and what the training rows of each stage read.

A dimensions file mixes two audiences. ``extract``, the ``describe`` steps and
``dataset`` read *what a value is* and *what the describer is shown* (its
source, kind, range, labels, the ``[Data]`` line, the scale sentence); the
training-data steps (``data.*``) read *how it is asked and answered* (the
question, the ``task_id``, the target text). Fingerprinting the whole file in
every step would make an edited question invalidate the scores, the
descriptions and everything below them. Each step therefore reads the file
through a view (``FileView`` in :mod:`autosqa.core.rundir`) and is
fingerprinted by the hash of that view only:

``datagen_view``
    Every declaration without ``question`` / ``question_file``, ``task_id``,
    ``params.target`` (the stage-1 answer text), ``eval`` and ``qc``. Read by
    ``extract``, the ``describe`` steps and ``dataset``. Nothing these steps
    compute reads the dropped keys -- the leak detector of the ``describe``
    steps is generated from what the describer is shown
    (:mod:`autosqa.core.text.leak`), never from a target -- so editing a
    question, a ``task_id``, a target template or an evaluation / QC setting
    makes none of them STALE.
``training_view_stage1`` / ``training_view_stage2``
    What a training row of that stage is built from, for the dimensions of
    that stage only: ``name``, ``kind``, ``stage``, ``task_id``, the question
    **text** (a ``question_file`` is read, so editing that file counts) and
    ``params``. Read by ``data.stage1`` and ``data.stage2``; ``data.replay``
    and ``data.val_small`` read their rows and follow them. A stage-1 edit
    leaves ``data.stage2`` up to date and the other way round.

**Plug-in files.** A declaration may name a plug-in file (``kind:
./my_kinds.py:PercentKind``, ``target.formatter: ./fmt.py:noise_line``,
``label_space.use: ./spaces.py:make``). A view adds, per declaration,
``plugins: {spec: sha256 of the file}`` for the specs its steps use: the kind
and every object the kind resolves except the target formatter in the datagen
view (plus ``label_space.use``); the kind and every object the kind resolves
in the training views. An edited plug-in file therefore makes exactly the
steps that run it STALE. Built-in names and ``pkg.mod:Symbol`` specs add
nothing (the same rule as for the plug-ins of ``run.yaml``).

All views are lists in declaration order (the order is the record field order
and the stage-1 task order). A comment or a re-indentation changes none of them.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError
from autosqa.core.hashing import sha256_file
from autosqa.core.registry import FILE_VIEWS, plugin_file
from autosqa.dimensions.loader import load_dimensions
from autosqa.dimensions.spec import DimensionSpec

__all__ = [
    "DATAGEN_VIEW",
    "TRAINING_VIEWS",
    "datagen_view",
    "training_view_stage1",
    "training_view_stage2",
]

#: Sidecar spellings of the views (``pkg.mod:function`` resolves without registration).
DATAGEN_VIEW = "autosqa.dimensions.views:datagen_view"
TRAINING_VIEWS = {
    1: "autosqa.dimensions.views:training_view_stage1",
    2: "autosqa.dimensions.views:training_view_stage2",
}

#: ``params`` keys that only shape the training answer (stage-1 target text).
TRAINING_ONLY_PARAMS = frozenset({"target"})
#: ``spec.resolved`` registries that only shape the training answer.
TRAINING_ONLY_RESOLVED = frozenset({"formatter"})


def _load(path: Path) -> list[DimensionSpec]:
    # A view is also computed by `autosqa run status`, in a process that may not have imported the built-ins:
    # the bare names of the dimensions file (kinds, formatters, label spaces) must resolve there too.
    import autosqa.builtins  # noqa: F401

    return load_dimensions(path)


def _plugin_digests(specs: Iterable[Any]) -> dict[str, str]:
    """``{spec: sha256}`` of every ``./file.py:Symbol`` / ``/abs/file.py:Symbol`` spec; other spellings add nothing."""
    out: dict[str, str] = {}
    for spec in specs:
        path = plugin_file(spec)
        if path is None or spec in out:
            continue
        try:
            out[spec] = sha256_file(path)
        except OSError as exc:
            raise ConfigError(f"plug-in file of {spec!r} cannot be read: {exc}", path="dimensions") from None
    return out


def _with_plugins(entry: dict[str, Any], specs: Iterable[Any]) -> dict[str, Any]:
    plugins = _plugin_digests(specs)
    if plugins:
        entry["plugins"] = plugins
    return entry


def _label_space_use(spec: DimensionSpec) -> list[Any]:
    cfg = spec.params.get("label_space")
    return [cfg["use"]] if isinstance(cfg, dict) and "use" in cfg else []


@FILE_VIEWS.register("dimensions.datagen")
def datagen_view(path: Path) -> list[dict[str, Any]]:
    """The declarations as the generation steps use them; see the module docstring."""
    out = []
    for spec in _load(path):
        entry = {
            "name": spec.name,
            "kind": spec.kind,
            "source": spec.source,
            "stage": spec.stage,
            "display": spec.display,
            "probe": spec.probe,
            "params": {k: v for k, v in spec.params.items() if k not in TRAINING_ONLY_PARAMS},
        }
        resolved = [name for registry, name in spec.resolved if registry not in TRAINING_ONLY_RESOLVED]
        out.append(_with_plugins(entry, [*resolved, *_label_space_use(spec)]))
    return out


def _training_view(path: Path, stage: int) -> list[dict[str, Any]]:
    return [
        _with_plugins(
            {
                "name": spec.name,
                "kind": spec.kind,
                "stage": spec.stage,
                "task_id": spec.task_id,
                "question": spec.question,
                "params": dict(spec.params),
            },
            [name for _registry, name in spec.resolved],
        )
        for spec in _load(path)
        if spec.stage == stage
    ]


@FILE_VIEWS.register("dimensions.training.stage1")
def training_view_stage1(path: Path) -> list[dict[str, Any]]:
    """The stage-1 declarations as ``data.stage1`` uses them; see the module docstring."""
    return _training_view(path, 1)


@FILE_VIEWS.register("dimensions.training.stage2")
def training_view_stage2(path: Path) -> list[dict[str, Any]]:
    """The stage-2 declarations as ``data.stage2`` uses them; see the module docstring."""
    return _training_view(path, 2)
