"""Reading the ``noise_prep`` section: required keys, path resolution, summaries.

Every key the computation needs is read with :func:`require_key`, which raises
:class:`~autosqa.core.errors.ConfigError` carrying the dotted YAML path when
the key is absent or has the wrong type; nothing falls back to a default.

Paths named in the configuration (label tables, ontology, exclusion list) are
relative to the preset file the run was initialised from
(``run.provenance.preset``, see :meth:`autosqa.core.rundir.RunDir.preset_dir`);
source roots are relative to the run directory. The section is split per
step (:data:`POOL_SECTION`, :data:`SPLIT_SECTION`, :data:`PLAN_SECTION`)
because a step is fingerprinted by its whole configuration section: one flat
section would make the catalog stale whenever the sampling seed changes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.config import MISSING
from autosqa.core.errors import ConfigError

__all__ = [
    "PLAN_SECTION",
    "POOL_SECTION",
    "SECTION",
    "SPLIT_SECTION",
    "check_unknown_keys",
    "format_ids",
    "print_summary",
    "require_key",
    "require_ratios",
    "resolve_path",
]

#: The ``noise_prep`` section holds one subtree per step, so that editing the sampler never makes the
#: catalog stale: ``noise_prep.pool`` (sources; read by ``noise.catalog``), ``noise_prep.split`` (read by
#: ``noise.split``) and ``noise_prep.plan`` (label space, sampling, speech split; read by ``noise.plan``).
SECTION = "noise_prep"
POOL_SECTION = "noise_prep.pool"
SPLIT_SECTION = "noise_prep.split"
PLAN_SECTION = "noise_prep.plan"


def require_key(mapping: Mapping[str, Any], key: str, *, where: str, type_: Any = None, nullable: bool = False) -> Any:
    """``mapping[key]``, or :class:`ConfigError` at ``<where>.<key>``.

    ``type_`` (a type or tuple of types) is checked when given; ``bool`` is
    never accepted for a numeric type. ``nullable`` allows an explicit
    ``null`` (the key must still be present).
    """
    path = f"{where}.{key}"
    if not isinstance(mapping, Mapping):
        raise ConfigError(f"expected a mapping, got {type(mapping).__name__}", path=where)
    value = mapping.get(key, MISSING)
    if value is MISSING:
        raise ConfigError("missing required key", path=path)
    if value is None:
        if nullable:
            return None
        raise ConfigError("must not be null", path=path)
    if type_ is not None:
        types = type_ if isinstance(type_, tuple) else (type_,)
        ok = isinstance(value, types) and not (isinstance(value, bool) and bool not in types)
        if not ok:
            expected = " or ".join(t.__name__ for t in types)
            raise ConfigError(f"expected {expected}, got {type(value).__name__} ({value!r})", path=path)
    return value


def check_unknown_keys(mapping: Mapping[str, Any], allowed: Iterable[str], *, where: str) -> None:
    unknown = sorted(str(k) for k in mapping if k not in set(allowed))
    if unknown:
        raise ConfigError(f"unknown key(s) {unknown}; allowed: {sorted(allowed)}", path=where)


def require_ratios(mapping: Mapping[str, Any], *, where: str, n: int = 3) -> tuple[float, ...]:
    """``ratios``: a list of ``n`` numbers in [0, 1] summing to at most 1."""
    ratios = require_key(mapping, "ratios", where=where, type_=list)
    path = f"{where}.ratios"
    if len(ratios) != n or not all(isinstance(r, (int, float)) and not isinstance(r, bool) for r in ratios):
        raise ConfigError(f"expected a list of {n} numbers, got {ratios!r}", path=path)
    if any(r < 0 or r > 1 for r in ratios) or sum(ratios) > 1 + 1e-9:
        raise ConfigError(f"ratios must lie in [0, 1] and sum to at most 1, got {ratios!r}", path=path)
    return tuple(float(r) for r in ratios)


def resolve_path(value: Any, base: Path, *, path: str) -> Path:
    """A path from the configuration, relative to ``base`` unless absolute."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"expected a file path, got {value!r}", path=path)
    file = Path(value).expanduser()
    return file if file.is_absolute() else base / file


def format_ids(ids: Sequence[Any], limit: int = 20) -> str:
    """``id1, id2, ... (+N more)`` for error messages that name offending records."""
    shown = ", ".join(str(i) for i in ids[:limit])
    rest = len(ids) - limit
    return f"{shown} (+{rest} more)" if rest > 0 else shown


def print_summary(step: str, lines: Iterable[str]) -> None:
    """The one-block summary every noise step prints when it finishes."""
    print(f"== {step} ==")
    for line in lines:
        print(f"  {line}")
