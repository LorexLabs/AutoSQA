"""Building a label space from its ``label_space:`` declaration, and the files it names.

A label space (:class:`autosqa.dimensions.label_space.LabelSpace`) says what a
label string *is*: ``canon(s)`` folds spellings to one canonical label (or
``None`` for an unknown one), ``labels()`` lists the vocabulary,
``category(label)`` gives a coarse family and ``relation(a, b)`` compares two
labels. The plan pools noise clips by ``canon(label)``, so the space decides
which clips are "the same class" for sampling; the same object later formats
targets and scores predictions.

``use`` names a factory of ``LABEL_SPACES`` (``autosqa.core.registry``):
``flat`` is registered by :mod:`autosqa.dimensions.label_space`, the two
AudioSet spaces by :mod:`autosqa.datagen.noise_prep.audioset.label_spaces`;
a factory takes ``(cfg, *, base_dir, catalog_labels)`` and declares
``file_keys``, which is how :func:`label_space_files` knows which keys of the
declaration to fingerprint without knowing the space.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, RegistryError
from autosqa.datagen.noise_prep.config import PLAN_SECTION, require_key, resolve_path
from autosqa.datagen.noise_prep.registry import LABEL_SPACES
from autosqa.dimensions.label_space import LabelSpace, check_file_keys, flat_label_space

__all__ = ["build_label_space", "flat_label_space", "label_space_files"]


def _factory(cfg: Any, where: str) -> tuple[str, Any]:
    if not isinstance(cfg, Mapping):
        raise ConfigError("label_space must be a mapping with a 'use' key", path=where)
    use = require_key(cfg, "use", where=where, type_=str)
    try:
        return use, LABEL_SPACES.get(use)
    except RegistryError as exc:
        raise ConfigError(str(exc), path=f"{where}.use") from None


def build_label_space(
    cfg: Any, *, base_dir: Path, catalog_labels: Sequence[str] | None = None, where: str = f"{PLAN_SECTION}.label_space"
) -> LabelSpace:
    """Resolve ``cfg["use"]`` in ``LABEL_SPACES`` and build the space from the remaining keys."""
    use, factory = _factory(cfg, where)
    check_file_keys(cfg, factory, use=use, path=where)
    rest = {k: v for k, v in cfg.items() if k != "use"}
    try:
        space = factory(rest, base_dir=Path(base_dir), catalog_labels=catalog_labels)
    except ConfigError as exc:
        if not exc.path or not (exc.path == "label_space" or exc.path.startswith("label_space.")):
            raise
        # A factory that names keys relative to the declaration: prefix them with where the declaration sits.
        message = str(exc).split(" (", 1)[0]
        sub = exc.path[len("label_space") :]
        raise ConfigError(message, path=f"{where}{sub}", source=exc.source) from None
    for method in ("canon", "labels", "category", "relation"):
        if not callable(getattr(space, method, None)):
            raise ConfigError(f"label space '{use}' lacks the {method}() method of the LabelSpace protocol", path=f"{where}.use")
    return space


def label_space_files(cfg: Any, *, base_dir: Path, where: str = f"{PLAN_SECTION}.label_space") -> dict[str, Path]:
    """The files a ``label_space`` declaration names (the factory's ``file_keys``), for fingerprinting."""
    use, factory = _factory(cfg, where)
    out: dict[str, Path] = {}
    for key in check_file_keys(cfg, factory, use=use, path=where):
        value = cfg[key]
        if value is not None:
            out[f"label_space:{key}"] = resolve_path(value, base_dir, path=f"{where}.{key}")
    return out
