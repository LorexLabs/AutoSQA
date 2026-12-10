"""The ``data:`` section of ``run.yaml``.

::

    data:
      val_small: {stage1: 3000, stage2: 1500, seed: 42}   # data.val_small: rows drawn from val for in-training evaluation
      replay: {hours_per_task: 20, seed: 42}              # data.replay: stage-1 rows mixed into stage-2 training
      max_missing: 0                                      # a gate of `extract` (docs/dataset_records.md)

``data.stage1`` and ``data.stage2`` take no keys: the rows follow from the
dimensions file. ``val_small`` and ``replay`` have no package defaults (a
sample size is a property of the dataset, not of the code); a step that needs
a missing key stops with a :class:`~autosqa.core.errors.ConfigError` naming it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from autosqa.core.config import MISSING, ConfigError, get_path
from autosqa.core.rundir import RunDir

__all__ = [
    "DATA_KEYS",
    "REPLAY_SECTION",
    "VAL_SMALL_SECTION",
    "check_data_section",
    "read_replay",
    "read_val_small",
]

VAL_SMALL_SECTION = "data.val_small"
REPLAY_SECTION = "data.replay"
#: Every key the ``data:`` section accepts (``max_missing`` is read by ``extract``).
DATA_KEYS = ("val_small", "replay", "max_missing")


def check_data_section(run: RunDir) -> None:
    """The ``data:`` section, when present, is a mapping of known keys only."""
    raw = get_path(run.config.raw, "data")
    if raw is MISSING or raw is None:
        return
    if not isinstance(raw, Mapping):
        raise ConfigError(f"expected a mapping, got {type(raw).__name__}", path="data", source=str(run.run_yaml))
    unknown = sorted(str(k) for k in raw if k not in DATA_KEYS)
    if unknown:
        raise ConfigError(f"unknown key(s) {unknown}; accepted: {list(DATA_KEYS)}", path="data", source=str(run.run_yaml))


def _section(run: RunDir, path: str, keys: tuple[str, ...]) -> dict[str, Any]:
    source = str(run.run_yaml)
    raw = get_path(run.config.raw, path)
    if raw is MISSING or raw is None:
        raise ConfigError(f"missing required section (keys: {', '.join(keys)})", path=path, source=source)
    if not isinstance(raw, Mapping):
        raise ConfigError(f"expected a mapping, got {type(raw).__name__}", path=path, source=source)
    unknown = sorted(str(k) for k in raw if k not in keys)
    if unknown:
        raise ConfigError(f"unknown key(s) {unknown}; accepted: {list(keys)}", path=path, source=source)
    missing = [k for k in keys if k not in raw]
    if missing:
        raise ConfigError("missing required key", path=f"{path}.{missing[0]}", source=source)
    return dict(raw)


def _int(value: Any, path: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"expected an integer >= {minimum}, got {value!r}", path=path)
    return value


def read_val_small(run: RunDir, *, has_stage2: bool) -> dict[str, Any]:
    """``{stage1, stage2, seed}``; ``stage2`` must be ``null`` exactly when no stage-2 dimension is declared."""
    cfg = _section(run, VAL_SMALL_SECTION, ("stage1", "stage2", "seed"))
    out = {
        "stage1": _int(cfg["stage1"], f"{VAL_SMALL_SECTION}.stage1", minimum=1),
        "seed": _int(cfg["seed"], f"{VAL_SMALL_SECTION}.seed", minimum=0),
    }
    if has_stage2:
        out["stage2"] = _int(cfg["stage2"], f"{VAL_SMALL_SECTION}.stage2", minimum=1)
    elif cfg["stage2"] is not None:
        raise ConfigError(
            f"the dimensions declare no stage-2 dimension, so there is no stage-2 subset to draw; set it to null "
            f"(got {cfg['stage2']!r})",
            path=f"{VAL_SMALL_SECTION}.stage2",
            source=str(run.run_yaml),
        )
    else:
        out["stage2"] = None
    return out


def read_replay(run: RunDir) -> dict[str, Any]:
    """``{hours_per_task, seed}``."""
    cfg = _section(run, REPLAY_SECTION, ("hours_per_task", "seed"))
    hours = cfg["hours_per_task"]
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not hours > 0:
        raise ConfigError(f"expected a positive number of hours, got {hours!r}", path=f"{REPLAY_SECTION}.hours_per_task")
    return {"hours_per_task": float(hours), "seed": _int(cfg["seed"], f"{REPLAY_SECTION}.seed", minimum=0)}
