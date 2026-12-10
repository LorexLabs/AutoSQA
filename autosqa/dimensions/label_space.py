"""Label spaces: the vocabulary an event dimension's labels are drawn from.

An event dimension may declare where its labels live so that later stages can
canonicalise a written label, look up its category and decide how two labels
relate (the type metric accepts an ancestor, for example). Two declarations
are recognised in ``params.label_space``:

``{from: distortions}``
    The names of the distortions registered in the pipeline; a flat space built
    with :func:`from_distortions` once the distortion registry is populated.
``{use: <factory>, <file key>: <path|null>, ...}``
    The registry form shared with the ``noise_prep`` section: ``use`` names a
    factory of ``autosqa.core.registry.LABEL_SPACES`` -- the built-in ``flat``
    (registered here), ``audioset_leaves``
    (``autosqa.datagen.noise_prep.audioset``), ``pkg.mod:factory`` or a
    ``./file.py:factory`` spelling. A factory is called as ``factory(cfg, *,
    base_dir, catalog_labels)`` with the declaration minus ``use`` and declares
    ``file_keys``: the keys of its declaration that name files. The generic
    code knows nothing else about a space: it checks that every file key is
    present (a path, or ``null`` when the factory allows it) and fingerprints
    those files; what the keys mean is the factory's business.

``flat`` (:class:`FlatLabelSpace`, ``file_keys = ("table",)``)::

    label_space: {use: flat, table: labels.csv}   # CSV: label[,category][,aliases]; aliases '|'-separated
    label_space: {use: flat, table: null}         # vocabulary = the distinct labels handed in (the noise catalog)

Paths are relative to the file the declaration sits in (the dimensions YAML,
the preset). Only the shape of the declaration is validated at load time;
the space itself is instantiated by the stage that needs it:
:func:`label_space_for` builds the space of an event dimension for a run
(``extract`` refuses an event whose label is outside it), the noise plan
builds its own through ``autosqa.datagen.noise_prep.label_spaces.build_label_space``.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from autosqa.core.errors import ConfigError, RegistryError
from autosqa.core.registry import LABEL_SPACES

__all__ = [
    "FlatLabelSpace",
    "LabelSpace",
    "check_file_keys",
    "factory_file_keys",
    "flat_label_space",
    "from_distortions",
    "label_space_files_for",
    "label_space_for",
    "validate_label_space_config",
]

#: Relations :meth:`LabelSpace.relation` may return.
RELATIONS = ("exact", "ancestor", "descendant", "unrelated", "unknown")


@runtime_checkable
class LabelSpace(Protocol):
    """What every label space offers."""

    def canon(self, label: str) -> str | None:
        """The canonical label for ``label`` (through aliases), or ``None`` if unknown."""

    def labels(self) -> Sequence[str]:
        """All canonical labels, in table order."""

    def category(self, label: str) -> str | None:
        """The top-level category of a canonical label, or ``None``."""

    def relation(self, a: str, b: str) -> str:
        """How ``a`` relates to ``b``: one of :data:`RELATIONS`.

        ``ancestor`` means ``a`` is an ancestor of ``b``; ``unknown`` means at
        least one of the two is not in the space.
        """


class FlatLabelSpace:
    """A flat vocabulary: canonical form is the label itself, aliases map onto it.

    Rows are ``(label, category, aliases)`` where ``aliases`` is a
    ``|``-separated string (or ``None``). Two labels relate as ``exact`` or
    ``unrelated``; a flat space has no hierarchy.
    """

    def __init__(self, rows: Iterable[tuple[str, str | None, str | None]]):
        self._labels: list[str] = []
        self._category: dict[str, str | None] = {}
        self._alias: dict[str, str] = {}
        for label, category, aliases in rows:
            label = str(label).strip()
            if not label:
                raise ConfigError("label space row has an empty label")
            if label in self._category:
                raise ConfigError(f"label space lists '{label}' twice")
            self._labels.append(label)
            self._category[label] = str(category).strip() if category not in (None, "") else None
            for alias in str(aliases or "").split("|"):
                alias = alias.strip()
                if not alias or alias == label:
                    continue
                owner = self._alias.get(alias)
                if owner is not None and owner != label:
                    raise ConfigError(f"alias '{alias}' is claimed by both '{owner}' and '{label}'")
                self._alias[alias] = label

    @classmethod
    def from_table(
        cls,
        path: str | Path,
        *,
        label_col: str = "label",
        category_col: str = "category",
        aliases_col: str = "aliases",
    ) -> FlatLabelSpace:
        """Build from a CSV with a ``label`` column and optional category/aliases columns."""
        path = Path(path)
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or label_col not in reader.fieldnames:
                raise ConfigError(f"label table {path} has no '{label_col}' column", source=str(path))
            rows = [(r[label_col], r.get(category_col), r.get(aliases_col)) for r in reader]
        return cls(rows)

    def canon(self, label: str) -> str | None:
        label = str(label).strip()
        if label in self._category:
            return label
        return self._alias.get(label)

    def labels(self) -> Sequence[str]:
        return tuple(self._labels)

    def category(self, label: str) -> str | None:
        canonical = self.canon(label)
        return None if canonical is None else self._category[canonical]

    def relation(self, a: str, b: str) -> str:
        ca, cb = self.canon(a), self.canon(b)
        if ca is None or cb is None:
            return "unknown"
        return "exact" if ca == cb else "unrelated"

    def __len__(self) -> int:
        return len(self._labels)

    def __contains__(self, label: object) -> bool:
        return isinstance(label, str) and self.canon(label) is not None


def from_distortions(names: Iterable[str]) -> FlatLabelSpace:
    """The flat space of distortion names (no categories, no aliases)."""
    return FlatLabelSpace((name, None, None) for name in names)


@LABEL_SPACES.register("flat")
def flat_label_space(
    cfg: Mapping[str, Any], *, base_dir: Path, catalog_labels: Sequence[str] | None = None
) -> FlatLabelSpace:
    """A flat vocabulary from ``table`` (CSV ``label[,category][,aliases]``), or from ``catalog_labels`` when it is null."""
    unknown = sorted(str(k) for k in cfg if k != "table")
    if unknown:
        raise ConfigError(f"unknown key(s) {unknown} for label space 'flat'; allowed: table", path="label_space")
    if "table" not in cfg:
        raise ConfigError("label space 'flat' needs 'table' (a CSV path, or null)", path="label_space.table")
    table = cfg["table"]
    if table is None:
        if catalog_labels is None:
            raise ConfigError(
                "label_space 'flat' with table: null takes its vocabulary from the catalog, which is not available here",
                path="label_space.table",
            )
        return FlatLabelSpace((label, None, None) for label in sorted(set(catalog_labels)))
    if not isinstance(table, str) or not table.strip():
        raise ConfigError(f"expected a file path or null, got {table!r}", path="label_space.table")
    path = Path(table).expanduser()
    path = path if path.is_absolute() else Path(base_dir) / path
    if not path.is_file():
        raise ConfigError(f"label table not found: {path}", path="label_space.table")
    return FlatLabelSpace.from_table(path)


flat_label_space.file_keys = ("table",)  # type: ignore[attr-defined]


def factory_file_keys(factory: Any, *, use: str, path: str = "label_space") -> tuple[str, ...]:
    """The ``file_keys`` a label-space factory declares; a factory without them is refused."""
    keys = getattr(factory, "file_keys", None)
    if not isinstance(keys, (tuple, list)) or not all(isinstance(k, str) and k for k in keys):
        raise ConfigError(
            f"label space factory '{use}' does not declare file_keys, the keys of its declaration that name files "
            "(set for example my_space.file_keys = ('table',), or () when it reads no file); without it the files "
            "could not be fingerprinted",
            path=f"{path}.use",
        )
    return tuple(keys)


def check_file_keys(cfg: Mapping[str, Any], factory: Any, *, use: str, path: str = "label_space") -> tuple[str, ...]:
    """Every key the factory lists in ``file_keys`` must be present in ``cfg`` with a path or ``null``."""
    keys = factory_file_keys(factory, use=use, path=path)
    for key in keys:
        if key not in cfg:
            raise ConfigError(
                f"label space '{use}' needs the key '{key}' (a file path, or null when the space allows it)",
                path=f"{path}.{key}",
            )
        value = cfg[key]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ConfigError(f"label_space.{key} must be a file path or null", path=f"{path}.{key}")
    return keys


def validate_label_space_config(cfg: Any, *, path: str = "params.label_space") -> None:
    """Check the shape of a ``label_space`` declaration through its factory's ``file_keys``.

    ``{from: distortions}`` is accepted as is. Otherwise ``use`` must resolve
    in ``LABEL_SPACES`` and every key the factory lists in ``file_keys`` must
    be present with a path or ``null``. Raises :class:`ConfigError` otherwise.
    """
    if not isinstance(cfg, dict):
        raise ConfigError("label_space must be a mapping such as {from: distortions} or {use: flat, table: ...}", path=path)
    if "from" in cfg:
        if set(cfg) != {"from"} or cfg["from"] != "distortions":
            raise ConfigError("the only supported 'from' declaration is {from: distortions}", path=path)
        return
    use = cfg.get("use")
    if not isinstance(use, str) or not use.strip():
        raise ConfigError(
            "label_space needs 'use' (a LABEL_SPACES registry name, 'pkg.mod:factory' or './file.py:factory') "
            "or is {from: distortions}",
            path=f"{path}.use",
        )
    try:
        factory = LABEL_SPACES.get(use)
    except RegistryError as exc:
        raise ConfigError(str(exc), path=f"{path}.use") from None
    check_file_keys(cfg, factory, use=use, path=path)


def _dimensions_dir(run: Any) -> Path:
    """Directory of the run's dimensions file: what a table path inside a ``label_space`` declaration is relative to."""
    from autosqa.datagen.corpus.config import resolve_run_path

    return resolve_run_path(run, run.config.require("dimensions", str), key="dimensions").parent


def label_space_for(spec: Any, run: Any) -> LabelSpace | None:
    """The :class:`LabelSpace` an event dimension of ``run`` draws its labels from, or ``None`` when it declares none.

    ``spec`` is a :class:`~autosqa.dimensions.spec.DimensionSpec`, ``run`` a
    :class:`~autosqa.core.rundir.RunDir`. ``{from: distortions}`` gives the
    names of the distortions the run enables (``distortion.subtypes`` of
    ``run.yaml``; built-ins must be registered); ``{use: ...}`` calls the
    ``LABEL_SPACES`` factory with ``base_dir`` = the dimensions file's
    directory and, for a space that takes its vocabulary from the noise
    catalog (``flat`` with ``table: null``), the labels of ``steps/noise.catalog``.
    """
    cfg = spec.params.get("label_space")
    if cfg is None:
        return None
    where = f"dimension '{spec.name}': params.label_space"
    validate_label_space_config(cfg, path=where)
    if "from" in cfg:
        import autosqa.builtins  # noqa: F401  (the distortion registry must be populated)
        from autosqa.datagen.distortion import enabled_distortion_names

        return from_distortions(enabled_distortion_names(run.config))
    from autosqa.datagen.noise_prep.label_spaces import build_label_space

    catalog_labels: list[str] | None = None
    if run.read_state("noise.catalog") is not None and run.records_path("noise.catalog").is_file():
        catalog_labels = [rec["label"] for rec in run.iter_records("noise.catalog")]
    return build_label_space(cfg, base_dir=_dimensions_dir(run), catalog_labels=catalog_labels, where=where)


def label_space_files_for(spec: Any, run: Any) -> dict[str, Path]:
    """The files the ``label_space`` declaration of ``spec`` names, as ``{"label_space:<dim>:<key>": path}`` (for fingerprinting)."""
    cfg = spec.params.get("label_space")
    if cfg is None or "from" in cfg:
        return {}
    from autosqa.datagen.noise_prep.label_spaces import label_space_files

    files = label_space_files(cfg, base_dir=_dimensions_dir(run), where=f"dimension '{spec.name}': params.label_space")
    return {f"label_space:{spec.name}:{label.split(':', 1)[1]}": path for label, path in files.items()}

