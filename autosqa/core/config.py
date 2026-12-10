"""Run configuration: loading, merging, overrides, validation and hashing.

A run is driven by one fully expanded ``run.yaml`` inside the run directory.
It is produced once by ``autosqa run init`` from a preset and
``key.path=value`` overrides (:func:`expand_run_config`), and from
then on every step only *reads* it. Validation is explicit Python: helpers
raise :class:`ConfigError` carrying the dotted YAML path of the offending key.

The hash that a step stores in its sidecar is :func:`config_hash` of the
step's own configuration sections (one or more dotted paths of ``run.yaml``)
plus the run-level ``seed`` and ``sample_rate``, so editing an unrelated
section never invalidates a step.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from autosqa.core.errors import ConfigError
from autosqa.core.hashing import hash_obj

__all__ = [
    "RUN_YAML",
    "ConfigError",
    "RunConfig",
    "config_hash",
    "config_snapshot",
    "deep_merge",
    "diff_config",
    "expand_env",
    "expand_run_config",
    "flatten_config",
    "get_path",
    "has_env_vars",
    "load_yaml",
    "parse_override",
    "resolve_path",
    "safe_load_strict",
    "set_path",
    "strip_gate_keys",
]

#: File name of the expanded configuration inside a run directory.
RUN_YAML = "run.yaml"

#: Sentinel for "key absent" in :func:`get_path` and :func:`diff_config`.
MISSING: Any = object()


# -- paths -----------------------------------------------------------------------------

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def has_env_vars(text: Any) -> bool:
    """Whether ``text`` names an environment variable (``${VAR}`` or ``$VAR``)."""
    return isinstance(text, str) and _ENV_VAR_RE.search(text) is not None


def expand_env(text: str, *, key: str, source: str | None = None) -> str:
    """``text`` with every ``${VAR}`` / ``$VAR`` replaced by the variable's value, at the time of the call.

    An undefined (or empty) variable is a :class:`ConfigError` naming ``key``
    and the variable. The configuration keeps the unexpanded text: it is what
    the fingerprint sees, so a variable that points elsewhere on the next job
    (data staged on a node-local disk) makes nothing stale.
    """

    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        value = os.environ.get(name)
        if value is None or not value.strip():
            raise ConfigError(
                f"environment variable '{name}' is not set (needed to resolve {text!r}); export it before running",
                path=key,
                source=source,
            )
        return value

    return _ENV_VAR_RE.sub(replace, text)


def resolve_path(value: Any, base: str | os.PathLike[str] | None, *, key: str, source: str | None = None) -> Path:
    """The one resolver of every path in a configuration file.

    ``value`` must be a non-empty string (else :class:`ConfigError` naming
    ``key``). Environment variables are expanded first (:func:`expand_env`),
    ``~`` is expanded, and a path that is still relative is taken from
    ``base``: the directory of the file the value was written in (the
    preset, a corpus file) or, where a section says so, the run directory.
    With ``base=None`` a relative path is returned as is.
    """
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"expected a path, got {value!r}", path=key, source=source)
    path = Path(expand_env(value, key=key, source=source)).expanduser()
    if path.is_absolute() or base is None:
        return path
    return Path(base) / path


# -- loading and merging ---------------------------------------------------------


class _StrictLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that refuses a mapping with the same key twice.

    PyYAML silently keeps the last of two equal keys, so two ``labelers:``
    entries with the same id, or two corpora with the same code, would collapse
    into one without a word. Every configuration file goes through this loader.
    """

    def construct_mapping(self, node, deep=False):  # noqa: D102 - PyYAML hook
        if isinstance(node, yaml.MappingNode):
            seen: dict[object, int] = {}
            for key_node, _value_node in node.value:
                key = self.construct_object(key_node, deep=True)
                try:
                    hash(key)
                except TypeError:
                    continue  # unhashable keys are rejected by the base class with its own message
                line = key_node.start_mark.line + 1
                if key in seen:
                    raise yaml.constructor.ConstructorError(
                        None,
                        None,
                        f"duplicate key {key!r} (first on line {seen[key]}, again on line {line}); "
                        "every key of a mapping must be unique",
                        key_node.start_mark,
                    )
                seen[key] = line
        return super().construct_mapping(node, deep=deep)


def safe_load_strict(text: str) -> Any:
    """``yaml.safe_load`` that raises on duplicate mapping keys (see :class:`_StrictLoader`)."""
    return yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - SafeLoader subclass


def load_yaml(path: str | Path) -> dict:
    """Read a YAML file whose top level is a mapping.

    An empty file yields ``{}``. A non-mapping top level or a YAML syntax error
    raises :class:`ConfigError` naming the file.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read YAML file: {exc.strerror or exc}", source=str(path)) from exc
    try:
        data = safe_load_strict(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML: {exc}", source=str(path)) from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"top level must be a mapping, got {type(data).__name__}", source=str(path))
    return data


def deep_merge(base: Mapping, override: Mapping) -> dict:
    """Return a new dict with ``override`` merged into ``base``.

    Mappings merge recursively; lists and scalars in ``override`` replace the
    value in ``base``. Neither argument is modified.
    """
    out: dict = {k: copy.deepcopy(v) for k, v in base.items()}
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


# -- dotted paths -------------------------------------------------------------------


def _split_path(path: str) -> list[str]:
    parts = path.split(".") if path else []
    if not parts or any(p == "" for p in parts):
        raise ConfigError(f"malformed dotted key path {path!r}", path=path)
    return parts


def get_path(cfg: Mapping, path: str, default: Any = MISSING) -> Any:
    """Look up a dotted key path (``"noise.snr_db.max"``) in nested mappings.

    Returns ``default`` when any component is absent; if no default is given,
    the module-level ``MISSING`` sentinel is returned.
    """
    node: Any = cfg
    for part in _split_path(path):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def set_path(cfg: dict, path: str, value: Any) -> None:
    """Assign ``value`` at a dotted key path, creating intermediate mappings.

    Raises :class:`ConfigError` when an intermediate component exists but is
    not a mapping.
    """
    parts = _split_path(path)
    node = cfg
    for depth, part in enumerate(parts[:-1]):
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        elif not isinstance(child, dict):
            prefix = ".".join(parts[: depth + 1])
            raise ConfigError(
                f"cannot set {path!r}: {prefix!r} is a {type(child).__name__}, not a mapping",
                path=prefix,
            )
        node = child
    node[parts[-1]] = value


def flatten_config(cfg: Mapping, prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings into ``{dotted_path: leaf_value}``.

    Lists are leaves. Empty mappings produce no entry.
    """
    out: dict[str, Any] = {}
    for key, value in cfg.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            out.update(flatten_config(value, path))
        else:
            out[path] = value
    return out


def diff_config(old: Mapping, new: Mapping) -> list[tuple[str, Any, Any]]:
    """List ``(dotted_path, old_value, new_value)`` for every leaf that differs.

    Absent leaves are reported as ``MISSING``. Paths are sorted.
    """
    old_flat = flatten_config(old)
    new_flat = flatten_config(new)
    diffs = []
    for path in sorted(set(old_flat) | set(new_flat)):
        o = old_flat.get(path, MISSING)
        n = new_flat.get(path, MISSING)
        if o is MISSING or n is MISSING or o != n or type(o) is not type(n):
            diffs.append((path, o, n))
    return diffs


# -- overrides and expansion ----------------------------------------------------


def parse_override(text: str) -> tuple[str, Any]:
    """Parse one ``key.path=value`` override; the value is YAML-parsed.

    ``run.seed=7`` gives ``("run.seed", 7)``; ``x.y=[1, 2]`` gives a list;
    an empty value gives ``None``. Unquoted YAML 1.1 words such as ``on`` or
    ``yes`` become booleans: quote them (``key='"on"'``) to keep a string.
    """
    if "=" not in text:
        raise ConfigError(f"override {text!r} is not of the form key.path=value")
    key, _, raw = text.partition("=")
    key = key.strip()
    if not key:
        raise ConfigError(f"override {text!r} has an empty key")
    _split_path(key)
    try:
        value = safe_load_strict(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"override value for {key!r} is not valid YAML: {exc}", path=key) from exc
    return key, value


def _check_type(value: Any, type_: Any, path: str, source: str | None) -> Any:
    if type_ is None:
        return value
    types = type_ if isinstance(type_, tuple) else (type_,)
    ok = isinstance(value, types)
    if ok and isinstance(value, bool) and bool not in types:
        ok = False  # bool is an int subclass; never accept it where a number is required
    if not ok:
        expected = " or ".join(t.__name__ for t in types)
        raise ConfigError(
            f"expected {expected}, got {type(value).__name__} ({value!r})", path=path, source=source
        )
    return value


def _validate_run_section(cfg: Mapping, source: str | None) -> None:
    run = cfg.get("run", MISSING)
    if run is MISSING:
        raise ConfigError("missing required section", path="run", source=source)
    if not isinstance(run, Mapping):
        raise ConfigError(f"expected a mapping, got {type(run).__name__}", path="run", source=source)
    for key in ("seed", "sample_rate"):
        value = run.get(key, MISSING)
        if value is MISSING:
            raise ConfigError("missing required key", path=f"run.{key}", source=source)
        _check_type(value, int, f"run.{key}", source)
    if run["sample_rate"] <= 0:
        raise ConfigError(f"must be positive, got {run['sample_rate']}", path="run.sample_rate", source=source)


def expand_run_config(
    preset: Mapping,
    overrides: Sequence[str],
    *,
    preset_path: str | None = None,
) -> dict:
    """Build the fully expanded ``run.yaml`` mapping.

    The preset, then the ``key.path=value`` overrides. ``run.seed`` and
    ``run.sample_rate`` must exist and be integers. The origin of the result
    is recorded under ``run.provenance``.
    """
    if not isinstance(preset, Mapping):
        raise ConfigError(f"preset must be a mapping, got {type(preset).__name__}", source=preset_path)
    cfg = deep_merge({}, preset)

    for text in overrides:
        key, value = parse_override(text)
        set_path(cfg, key, value)

    _validate_run_section(cfg, preset_path)
    cfg["run"]["provenance"] = {
        "preset": preset_path,
        "overrides": [str(o) for o in overrides],
    }
    return cfg


# -- hashing ----------------------------------------------------------------------


def config_snapshot(sections: Mapping[str, Any], run_level: Mapping) -> dict[str, Any]:
    """The object a step is fingerprinted by: ``{"sections": {path: section, ...}, "run": {...}}``.

    ``sections`` maps each dotted ``run.yaml`` path a step reads to that
    section's value -- a mapping, or the value itself when the path names a
    single key (``clip_id_prefix``, ``data.max_missing``); ``run_level`` is
    ``{"seed": ..., "sample_rate": ...}``. A sidecar stores this object
    verbatim so that a later run can print which key changed.
    """
    return {
        "sections": {str(k): dict(v) if isinstance(v, Mapping) else v for k, v in sections.items()},
        "run": dict(run_level),
    }


def config_hash(sections: Mapping[str, Any], run_level: Mapping) -> str:
    """Hash of :func:`config_snapshot` -- the ``config_hash`` stored in a step sidecar."""
    return hash_obj(config_snapshot(sections, run_level))


def strip_gate_keys(snapshot: dict[str, Any], gate_keys: Sequence[str]) -> dict[str, Any]:
    """``snapshot`` (see :func:`config_snapshot`) without the leaves named by ``gate_keys``.

    A gate key is a dotted ``run.yaml`` path that lies *inside* one of the
    snapshot's sections (``labelers.nisqa.max_error_rate`` inside
    ``labelers.nisqa``); the leaf is removed from the section's copy, so that
    editing the gate does not change the hash. A key that is absent from the
    section, or that lies under no section at all, changes nothing. A key
    that *is* a section (or a prefix of one) is a programming error:
    :class:`ConfigError`.
    """
    out = copy.deepcopy(snapshot)
    sections: dict[str, Any] = out.get("sections", {})
    for key in gate_keys:
        _split_path(key)
        for section, value in sections.items():
            if key == section or section.startswith(key + "."):
                raise ConfigError(
                    f"gate key {key!r} is a whole configuration section; a gate must be a single key inside a section",
                    path=key,
                )
            if not key.startswith(section + "."):
                continue
            parts = key[len(section) + 1 :].split(".")
            node = value
            for part in parts[:-1]:
                node = node.get(part) if isinstance(node, Mapping) else None
                if node is None:
                    break
            if isinstance(node, dict):
                node.pop(parts[-1], None)
    return out


# -- RunConfig ---------------------------------------------------------------------


class RunConfig:
    """A loaded, fully expanded ``run.yaml`` of one run directory.

    ``raw`` is the mapping as read; ``root`` the run directory. ``name`` is
    ``run.name`` when present, otherwise the run directory's base name.
    """

    def __init__(self, raw: Mapping, root: str | Path, *, source: str | None = None):
        self.raw: dict = dict(raw)
        self.root = Path(root)
        self.source = source or str(self.root / RUN_YAML)
        _validate_run_section(self.raw, self.source)
        self.seed: int = self.raw["run"]["seed"]
        self.sample_rate: int = self.raw["run"]["sample_rate"]
        name = self.raw["run"].get("name")
        self.name: str = name if isinstance(name, str) and name else self.root.name

    @classmethod
    def load(cls, root: str | Path) -> RunConfig:
        """Read ``<root>/run.yaml``."""
        root = Path(root)
        path = root / RUN_YAML
        if not path.is_file():
            raise ConfigError(f"no {RUN_YAML} in run directory {root} (create one with 'autosqa run init')")
        return cls(load_yaml(path), root, source=str(path))

    @property
    def run_level(self) -> dict[str, int]:
        """The run-level values that participate in every step's config hash."""
        return {"seed": self.seed, "sample_rate": self.sample_rate}

    def section(self, name: str) -> dict:
        """Deep copy of a configuration section (dotted paths allowed); missing gives ``{}``."""
        value = get_path(self.raw, name)
        if value is MISSING or value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ConfigError(
                f"expected a mapping section, got {type(value).__name__}", path=name, source=self.source
            )
        return copy.deepcopy(dict(value))

    def section_value(self, name: str) -> Any:
        """What a step listing ``name`` in ``config_section`` is fingerprinted by.

        A deep copy of the mapping section, ``{}`` when the path is missing or
        null, or -- when the path names a single key such as ``clip_id_prefix``
        or ``data.max_missing`` -- the scalar or list found there.
        """
        value = get_path(self.raw, name)
        if value is MISSING or value is None:
            return {}
        return copy.deepcopy(dict(value) if isinstance(value, Mapping) else value)

    def snapshot(self, sections: Sequence[str]) -> dict[str, Any]:
        """:func:`config_snapshot` of the named paths (mapping sections or single keys) against this configuration."""
        return config_snapshot({name: self.section_value(name) for name in sections}, self.run_level)

    def require(self, path: str, type_: Any = None) -> Any:
        """Value at a dotted path, or :class:`ConfigError`; optionally type-checked."""
        value = get_path(self.raw, path)
        if value is MISSING:
            raise ConfigError("missing required key", path=path, source=self.source)
        return _check_type(value, type_, path, self.source)

    def get(self, path: str, default: Any = None) -> Any:
        """Value at a dotted path or ``default``."""
        value = get_path(self.raw, path)
        return default if value is MISSING else value

    def __repr__(self) -> str:
        return f"RunConfig(name={self.name!r}, root={str(self.root)!r})"
