"""Name registries and plugin loading.

Every extensible slot of the pipeline (labelers, distortions, placements, noise and
corpus sources, selection rules, formatters, event parsers, LLM backends, dimension
kinds) is a :class:`Registry`: a table from a short name to the Python object that
implements it. Implementations add themselves with a decorator when their module is
imported::

    from autosqa.core.registry import LABELERS

    @LABELERS.register("nisqa")
    class NisqaLabeler(...): ...

Configuration files refer to an implementation with one of three spellings, all
accepted by :meth:`Registry.get`:

``nisqa``
    A bare name. It is looked up in the table and **never** triggers an import;
    the module that registers it must already have been imported (built-ins
    through :mod:`autosqa.builtins`, plugins through :func:`load_plugins`).
``pkg.mod:Symbol``
    A dotted module path and an attribute. The module is imported (normally, via
    ``sys.path``) and the attribute returned; any ``@register`` decorators in the
    module run as a side effect.
``./file.py:Symbol`` or ``/abs/file.py:Symbol``
    A file path and an attribute. The file is imported under a unique module name
    derived from its absolute path, so importing the same file twice returns the
    same module.

This module imports no feature module of the package: built-ins are registered by
importing their defining modules, which :mod:`autosqa.builtins` does in one place.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib
import importlib.util
import os
import re
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

from autosqa.core.config import expand_env, has_env_vars
from autosqa.core.errors import RegistryError

__all__ = [
    "CORPUS_SOURCES",
    "DISTORTIONS",
    "EVENT_PARSERS",
    "FILE_VIEWS",
    "FORMATTERS",
    "KINDS",
    "LABELERS",
    "LABEL_SPACES",
    "LLM_BACKENDS",
    "NOISE_SOURCES",
    "PLACEMENTS",
    "PLUGIN_MODULE_PREFIX",
    "Registry",
    "SELECT_RULES",
    "absolutize_plugin_spec",
    "import_file",
    "load_plugins",
    "plugin_file",
    "plugin_module_name",
]


#: Prefix of the synthetic module names given to plugin files imported by path.
PLUGIN_MODULE_PREFIX = "autosqa_plugin_"


class Registry[T]:
    """A table of named implementations of one kind (``"labeler"``, ``"distortion"``, ...).

    ``kind`` is only used in messages, in the singular ("unknown labeler 'x'").
    """

    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, T] = {}

    def __repr__(self) -> str:
        return f"Registry({self.kind!r}, {self.names()})"

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._items

    def __len__(self) -> int:
        return len(self._items)

    def names(self) -> list[str]:
        """Registered names, sorted."""
        return sorted(self._items)

    def register(self, name: str) -> Callable[[T], T]:
        """Decorator registering an object under ``name``.

        Registering a different object under an existing name raises
        :class:`RegistryError`; registering the very same object again is a no-op.
        """
        if not isinstance(name, str) or not name or ":" in name or name != name.strip():
            raise RegistryError(
                f"invalid {self.kind} name {name!r}: must be a non-empty string "
                "without ':' or surrounding whitespace"
            )

        def decorator(obj: T) -> T:
            existing = self._items.get(name)
            if existing is not None and existing is not obj:
                raise RegistryError(
                    f"{self.kind} '{name}' is already registered by {_describe(existing)}; "
                    f"refusing to overwrite it with {_describe(obj)}. If both come from the same "
                    "plugin file imported under two different spellings, use one spelling only."
                )
            self._items[name] = obj
            return obj

        return decorator

    def get(self, spec: str) -> T:
        """Resolve ``spec`` to an implementation.

        ``spec`` is a bare registered name (looked up, never imported), a
        ``pkg.mod:Symbol`` dotted spec, or a ``./file.py:Symbol`` /
        ``/abs/file.py:Symbol`` path spec (see the module docstring).
        """
        if not isinstance(spec, str):
            raise RegistryError(f"{self.kind} spec must be a string, got {type(spec).__name__}: {spec!r}")
        if ":" not in spec:
            return self._lookup(spec)

        module_part, _, symbol = spec.rpartition(":")
        parts = symbol.split(".")
        if not module_part or not all(p.isidentifier() for p in parts):
            raise RegistryError(
                f"malformed {self.kind} spec '{spec}': expected 'pkg.mod:Symbol' or './file.py:Symbol'"
            )
        if _looks_like_path(module_part):
            module = import_file(module_part)
        else:
            if not all(p.isidentifier() for p in module_part.split(".")):
                raise RegistryError(
                    f"malformed {self.kind} spec '{spec}': '{module_part}' is neither a dotted "
                    "module name nor a path to a .py file"
                )
            module = _import_module(module_part)
        return _resolve_symbol(module, parts, spec)

    # -- internals ---------------------------------------------------------------

    def _lookup(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError:
            raise RegistryError(self._unknown_message(name)) from None

    def _unknown_message(self, name: str) -> str:
        if _looks_like_path(name):
            return (
                f"{self.kind} spec '{name}' looks like a file or module path but has no ':Symbol' "
                "part; write './file.py:Symbol' or 'pkg.mod:Symbol'"
            )
        available = self.names()
        lines = [f"unknown {self.kind} '{name}'."]
        close = difflib.get_close_matches(name, available, n=3, cutoff=0.6)
        if close:
            lines.append(f"Did you mean: {', '.join(close)}?")
        if available:
            lines.append(f"Available {self.kind}s: {', '.join(available)}.")
        else:
            lines.append(
                f"No {self.kind}s are registered (built-ins register when 'autosqa.builtins' is "
                "imported, plugins when loaded with --plugins)."
            )
        lines.append(
            "A bare name is only looked up, never imported; use 'pkg.mod:Symbol' or "
            "'./file.py:Symbol' to load an unregistered implementation."
        )
        return " ".join(lines)


# One registry per extensible slot of the pipeline.
KINDS: Registry[Any] = Registry("kind")
LABELERS: Registry[Any] = Registry("labeler")
DISTORTIONS: Registry[Any] = Registry("distortion")
PLACEMENTS: Registry[Any] = Registry("placement")
NOISE_SOURCES: Registry[Any] = Registry("noise_source")
CORPUS_SOURCES: Registry[Any] = Registry("corpus_source")
SELECT_RULES: Registry[Any] = Registry("select_rule")
#: Label-space factories ``(cfg, *, base_dir, catalog_labels) -> LabelSpace`` with a ``file_keys`` attribute naming
#: the keys of ``cfg`` that are file paths (fingerprinted by the steps that build the space).
LABEL_SPACES: Registry[Any] = Registry("label_space")
FORMATTERS: Registry[Any] = Registry("formatter")
EVENT_PARSERS: Registry[Any] = Registry("event_parser")
LLM_BACKENDS: Registry[Any] = Registry("llm_backend")
#: Functions ``path -> JSON-serialisable object``: the part of an external file a step depends on
#: (``autosqa.core.rundir.FileView``). Sidecars store the ``pkg.mod:function`` spelling, which resolves without
#: registration, so ``autosqa run status`` can recompute a view in any process.
FILE_VIEWS: Registry[Any] = Registry("file_view")


def load_plugins(paths: Iterable[str | os.PathLike[str]]) -> None:
    """Import plugin code so that its ``@register`` decorators run.

    Each entry is, in this order of precedence:

    * an existing directory: it is inserted at the front of ``sys.path`` and every
      top-level ``*.py`` file in it whose name does not start with ``_`` is imported
      under its own file name (so sibling modules can import each other); the file
      name must therefore be a valid identifier, and sub-directories are not scanned;
    * an existing ``.py`` file: imported by path (see :func:`import_file`);
    * otherwise a dotted module name, imported from ``sys.path``.

    Anything that matches none of these raises :class:`RegistryError`.
    """
    for raw in paths:
        spec = os.fspath(raw)
        if not spec.strip():
            raise RegistryError("empty plugin spec (an empty string would silently mean the current directory)")
        path = Path(spec).expanduser()
        if path.is_dir():
            _load_plugin_dir(path)
        elif path.suffix == ".py" and path.is_file():
            import_file(path)
        elif _looks_like_path(spec):
            raise RegistryError(f"plugin path does not exist: {spec}")
        elif spec and all(p.isidentifier() for p in spec.split(".")):
            _import_module(spec)
        else:
            raise RegistryError(
                f"plugin spec '{spec}' is neither an existing directory, an existing .py file, "
                "nor a dotted module name"
            )


def import_file(path: str | os.PathLike[str]) -> ModuleType:
    """Import a Python source file by path and return its module.

    The module name is :func:`plugin_module_name` of the absolute path, so the same
    file always maps to the same name. A file that is already loaded, under any
    name (for example through a directory loaded by :func:`load_plugins`), is
    returned without being executed again.
    """
    text = os.fspath(path)
    resolved = Path(expand_env(text, key=text)).expanduser().resolve()
    if not resolved.is_file():
        raise RegistryError(f"plugin file not found: {text}")
    existing = _module_for_file(resolved)
    if existing is not None:
        return existing

    name = plugin_module_name(resolved)
    spec = importlib.util.spec_from_file_location(name, resolved)
    if spec is None or spec.loader is None:
        raise RegistryError(f"cannot load {resolved} as a Python module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        sys.modules.pop(name, None)
        raise RegistryError(f"importing plugin file {resolved} failed: {exc}") from exc
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def plugin_file(spec: Any) -> Path | None:
    """The source file of a ``./file.py:Symbol`` / ``/abs/file.py:Symbol`` spec, resolved; ``None`` otherwise.

    The registry's own reading of a spec: anything that is not a string, has
    no ``:Symbol`` part, or whose module part is a registered name or a dotted
    module (not a ``.py`` file) gives ``None``. The framework uses it to find
    every plug-in file named in a step's configuration and fingerprint it
    (``Step.external_files``), so an edited plug-in makes its step STALE.
    """
    if not isinstance(spec, str) or ":" not in spec:
        return None
    module_part, _, symbol = spec.rpartition(":")
    if not module_part or not all(p.isidentifier() for p in symbol.split(".")):
        return None
    if not module_part.endswith(".py") or not _looks_like_path(module_part):
        return None
    return Path(expand_env(module_part, key=spec)).expanduser().resolve()


def absolutize_plugin_spec(spec: Any, base: str | os.PathLike[str]) -> Any:
    """``./file.py:Symbol`` with a relative file made absolute against ``base``; anything else unchanged.

    ``autosqa run init`` applies this to every string of the expanded
    configuration (``base`` = the directory of the file the value was written
    in), so a run continued from another working directory still finds its
    plug-ins. A spec naming an environment variable is left as written (it is
    expanded when the plug-in is loaded).
    """
    if has_env_vars(spec) or plugin_file(spec) is None:
        return spec
    module_part, _, symbol = spec.rpartition(":")
    path = Path(module_part).expanduser()
    if path.is_absolute():
        return spec
    return f"{(Path(base) / path).resolve()}:{symbol}"


def plugin_module_name(path: str | os.PathLike[str]) -> str:
    """Unique, stable module name for a plugin file imported by path."""
    resolved = Path(path).expanduser().resolve()
    digest = hashlib.blake2b(str(resolved).encode("utf-8"), digest_size=8).hexdigest()
    stem = re.sub(r"\W", "_", resolved.stem)
    return f"{PLUGIN_MODULE_PREFIX}{stem}_{digest}"


# -- helpers ---------------------------------------------------------------------


def _load_plugin_dir(path: Path) -> None:
    root = path.resolve()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    importlib.invalidate_caches()
    for file in sorted(root.glob("*.py")):
        if file.name.startswith("_"):
            continue
        if not file.stem.isidentifier():
            raise RegistryError(
                f"plugin file {file} cannot be imported as module '{file.stem}': the file name is "
                "not a valid Python identifier. Rename the plugin file (or load it by path)."
            )
        existing = _module_for_file(file)
        if existing is not None:
            # Already imported (possibly by path under a synthetic name): make the
            # natural name resolve to the same module instead of executing it again.
            current = sys.modules.get(file.stem)
            if current is None:
                sys.modules[file.stem] = existing
            elif current is not existing:
                raise RegistryError(
                    f"plugin module '{file.stem}' in {root} was not loaded: that module name is already "
                    f"taken by {_describe(current)}. Rename the plugin file."
                )
            continue
        module = _import_module(file.stem)
        loaded = getattr(module, "__file__", None)
        if not isinstance(loaded, str) or Path(loaded).resolve() != file:
            raise RegistryError(
                f"plugin module '{file.stem}' in {root} was not loaded: that module name is already "
                f"taken by {_describe(module)}. Rename the plugin file."
            )


def _import_module(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RegistryError(f"cannot import module '{name}': {exc}") from exc


def _module_for_file(resolved: Path) -> ModuleType | None:
    """Return the already-imported module whose ``__file__`` is ``resolved``, if any."""
    for module in list(sys.modules.values()):
        try:
            file = getattr(module, "__file__", None)
        except Exception:  # lazy or proxy modules may refuse attribute access
            continue
        if not isinstance(file, str) or os.path.basename(file) != resolved.name:
            continue
        try:
            if Path(file).resolve() == resolved:
                return module
        except OSError:
            continue
    return None


def _resolve_symbol(module: ModuleType, parts: list[str], spec: str) -> Any:
    obj: Any = module
    for part in parts:
        try:
            obj = getattr(obj, part)
        except AttributeError:
            public = sorted(n for n in dir(obj) if not n.startswith("_"))
            close = difflib.get_close_matches(part, public, n=3)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise RegistryError(f"{spec}: {_describe(obj)} has no attribute '{part}'.{hint}") from None
    return obj


def _looks_like_path(text: str) -> bool:
    return text.endswith(".py") or "/" in text or "\\" in text or text.startswith((".", "~"))


def _describe(obj: Any) -> str:
    if isinstance(obj, ModuleType):
        file = getattr(obj, "__file__", None)
        return f"module '{obj.__name__}'" + (f" ({file})" if file else "")
    qualname = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
    module = getattr(obj, "__module__", None)
    if qualname and module:
        return f"{module}.{qualname}"
    return repr(obj)
