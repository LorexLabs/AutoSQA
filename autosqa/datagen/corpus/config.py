"""Corpus configuration files (``configs/corpora/<CODE>.yaml``).

One file per clean corpus. The generic keys are validated here; every other
top-level key is a *source option* that the corpus source named by ``source``
validates (``subsets``, ``speakers_file``, ``mls_language``, ...). A minimal
file for a directory of audio::

    code: KOR1
    language: ko
    source: local_dir
    audio_root: /data/korean
    include: ["**/*.wav", "**/*.flac"]
    file_id: relpath
    audio: {sample_rate: 16000, mono: true}

Generic keys
------------
``code``
    Corpus code, ``^[A-Za-z0-9]+$``; it becomes part of every clip id.
``language``
    Language tag written into the manifest and the dataset records.
``source``
    Registry key of the corpus source (``local_dir``, ``librispeech``,
    ``mls_hf``, ``pkg.mod:Class``, ``./file.py:Class``).
``audio_root``
    Directory the manifest's ``audio_path`` values are relative to.
``audio``
    ``{sample_rate, mono}``: what later stages enforce when they load a clip.
``include``, ``file_id``, ``speaker``
    Used by ``local_dir`` (globs under ``audio_root``; how the file id is
    derived from the relative path: ``relpath`` | ``stem`` |
    ``regex:"(?P<file_id>...)"`` | ``pyfunc:"pkg.mod:func"``; a regex with a
    ``speaker`` group applied to the relative path). Sources with a fixed
    layout reject them.
``metadata_csv``
    ``{path, key, format, max_missing}``: a table whose columns are merged
    into ``meta`` by joining ``key`` (``file_id`` or a meta key such as
    ``speaker``). ``format`` names a parser of the ``METADATA_TABLES``
    registry (:mod:`autosqa.datagen.corpus.speakers`): ``csv`` (default),
    ``mls_metainfo`` (the MLS ``metainfo.txt``), ``librispeech_speakers``
    (``SPEAKERS.TXT``) or ``./file.py:parser``. ``max_missing`` is the
    fraction of clips that may have no row in the table (default ``0``: any
    clip without a row is an error listing the ids).
``filtering``
    Optional ``{labelers: [...], rules: [{rule, ...params}, ...]}`` block; see
    :mod:`autosqa.datagen.filtering`.

Relative paths inside a corpus file (``audio_root``, ``metadata_csv.path``
and source options that name files) are resolved against the directory of
the corpus file itself, like ``question_file`` in a dimensions file, through
:func:`autosqa.core.config.resolve_path`: ``${VAR}`` / ``$VAR`` environment
variables are expanded when the path is used (``audio_root:
${SPEECH_ROOT}/LibriSpeech`` stages the corpus on a node-local disk per job
without making anything stale; an unset variable is an error naming the
key). Errors are :class:`~autosqa.core.errors.ConfigError` with the dotted
key path.

In a preset, ``corpora:`` is an ordered list of corpus files (relative to the
preset file: ``../corpora/LS.yaml``). ``autosqa run init`` expands every
entry into ``run.yaml`` (:func:`expand_corpora`): ``corpora.<CODE>`` holds
the corpus file's content minus its ``filtering`` block, with ``source_file``
(the absolute path of the corpus file) added and ``audio_root`` /
``metadata_csv.path`` made absolute, and ``filtering.<CODE>`` holds the
``filtering`` block. From then on the steps read only ``run.yaml``: editing a
key under ``corpora.<CODE>`` makes ``corpus.scan@CODE`` (and its downstream)
STALE, editing ``filtering.<CODE>`` makes only ``filtering.select@CODE``
STALE, and an edit of the corpus file itself is not seen until ``run init
--force`` is run again. :func:`corpus_configs_for_run` turns the expanded
entries back into :class:`CorpusConfig` objects.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autosqa.core.config import MISSING, ConfigError, get_path, has_env_vars, load_yaml, resolve_path
from autosqa.core.errors import ContractError, RegistryError
from autosqa.core.ids import validate_corpus_code
from autosqa.core.registry import Registry, absolutize_plugin_spec
from autosqa.core.rundir import RunDir

__all__ = [
    "CORPUS_KEYS",
    "SOURCE_FILE_KEY",
    "CorpusConfig",
    "FileIdRule",
    "FilteringConfig",
    "MetadataCsv",
    "absolutize_plugin_specs",
    "corpus_audio_root",
    "corpus_config_for_run",
    "corpus_configs_for_run",
    "expand_corpora",
    "expand_corpus_file",
    "load_corpus_config",
    "parse_corpus_config",
    "resolve_run_path",
    "run_corpus_codes",
]

#: Keys interpreted here; anything else is a source option.
CORPUS_KEYS = frozenset(
    {"code", "language", "source", "audio_root", "include", "file_id", "speaker", "metadata_csv", "audio", "filtering"}
)
#: Added to every ``corpora.<CODE>`` entry of ``run.yaml`` by ``run init``: the corpus file it was expanded from.
SOURCE_FILE_KEY = "source_file"
_METADATA_KEYS = ("path", "key", "format", "max_missing")
_FILE_ID_KINDS = ("relpath", "stem", "regex", "pyfunc")
_PYFUNC_REGISTRY: Registry[Callable[[str], str]] = Registry("file_id function")


def _strip_ext(relpath: str) -> str:
    stem, _, _ = relpath.rpartition("/")
    name = relpath[len(stem) + 1 :] if stem else relpath
    base = name.rsplit(".", 1)[0] if "." in name else name
    return f"{stem}/{base}" if stem else base


@dataclass(frozen=True)
class FileIdRule:
    """How ``local_dir`` derives a file id from the path relative to ``audio_root``."""

    spec: str
    kind: str
    pattern: re.Pattern[str] | None = None
    func: Callable[[str], str] | None = None

    def __call__(self, relpath: str) -> str:
        if self.kind == "relpath":
            return _strip_ext(relpath)
        if self.kind == "stem":
            return _strip_ext(relpath).rsplit("/", 1)[-1]
        if self.kind == "regex":
            assert self.pattern is not None
            m = self.pattern.search(relpath)
            if m is None or not m.group("file_id"):
                raise ContractError(f"file_id rule {self.spec!r} does not match '{relpath}'")
            return m.group("file_id")
        assert self.func is not None
        out = self.func(relpath)
        if not isinstance(out, str) or not out:
            raise ContractError(f"file_id function {self.spec!r} returned {out!r} for '{relpath}', expected a non-empty string")
        return out

    @classmethod
    def parse(cls, spec: Any, where: str, source: str | None) -> FileIdRule:
        if not isinstance(spec, str) or not spec.strip():
            raise ConfigError(
                "file_id must be 'relpath', 'stem', 'regex:<pattern with a (?P<file_id>...) group>' or "
                "'pyfunc:<pkg.mod:func | ./file.py:func>'",
                path=where,
                source=source,
            )
        spec = spec.strip()
        if spec in ("relpath", "stem"):
            return cls(spec=spec, kind=spec)
        kind, sep, arg = spec.partition(":")
        if not sep or kind not in ("regex", "pyfunc") or not arg:
            raise ConfigError(f"unknown file_id rule {spec!r}; expected one of {list(_FILE_ID_KINDS)}", path=where, source=source)
        if kind == "regex":
            try:
                pattern = re.compile(arg)
            except re.error as exc:
                raise ConfigError(f"file_id regex does not compile: {exc}", path=where, source=source) from None
            if "file_id" not in pattern.groupindex:
                raise ConfigError("file_id regex must define a named group (?P<file_id>...)", path=where, source=source)
            return cls(spec=spec, kind="regex", pattern=pattern)
        try:
            func = _PYFUNC_REGISTRY.get(arg)
        except RegistryError as exc:
            raise ConfigError(f"file_id function cannot be loaded: {exc}", path=where, source=source) from None
        if not callable(func):
            raise ConfigError(f"file_id function {arg!r} is not callable", path=where, source=source)
        return cls(spec=spec, kind="pyfunc", func=func)


@dataclass(frozen=True)
class MetadataCsv:
    """A metadata table joined into ``meta``: file, join key, parser name and the tolerated miss fraction."""

    path: Path
    key: str
    format: str = "csv"
    max_missing: float = 0.0


@dataclass(frozen=True)
class FilteringConfig:
    """The ``filtering:`` block: which labeler steps to join and the ordered rule chain."""

    labelers: tuple[str, ...]
    rules: tuple[dict[str, Any], ...]


@dataclass
class CorpusConfig:
    """A validated corpus file. ``options`` holds the source-specific keys, untouched."""

    code: str
    language: str
    source: str
    audio_root: Path
    audio: dict[str, Any]
    path: Path | None = None
    #: ``audio_root`` as written (unexpanded); what a manifest records when it names an environment variable.
    audio_root_text: str = ""
    include: tuple[str, ...] | None = None
    file_id: FileIdRule | None = None
    speaker_regex: re.Pattern[str] | None = None
    metadata_csv: MetadataCsv | None = None
    filtering: FilteringConfig | None = None
    options: dict[str, Any] = field(default_factory=dict)
    origin: str | None = None

    @property
    def base_dir(self) -> Path:
        """Directory relative paths in this file resolve against (the corpus file's directory)."""
        return self.path.parent if self.path is not None else Path.cwd()

    @property
    def source_name(self) -> str:
        """Where errors about this corpus point the user (``run.yaml`` section or the corpus file)."""
        if self.origin is not None:
            return self.origin
        return str(self.path) if self.path is not None else f"corpus {self.code}"

    def error(self, message: str, key: str | None = None) -> ConfigError:
        """A :class:`ConfigError` naming this file and ``key``."""
        return ConfigError(message, path=key, source=self.source_name)

    def resolve(self, value: str, key: str = "path") -> Path:
        return resolve_path(value, self.base_dir, key=key, source=self.source_name)

    def option(self, key: str, default: Any = None) -> Any:
        return self.options.get(key, default)


# -- parsing ------------------------------------------------------------------------------


def load_corpus_config(path: str | Path) -> CorpusConfig:
    """Read and validate one corpus YAML file."""
    path = Path(path)
    data = load_yaml(path)
    return parse_corpus_config(data, base_dir=path.parent, source=str(path), path=path)


def parse_corpus_config(
    data: Any,
    *,
    base_dir: str | Path | None = None,
    source: str | None = None,
    path: Path | None = None,
    key_prefix: str = "",
) -> CorpusConfig:
    """Validate an already-parsed corpus YAML document.

    ``key_prefix`` (``"corpora.LS."``) is prepended to the dotted key of
    every error, for a document that sits inside ``run.yaml``.
    """

    def fail(message: str, key: str | None = None) -> ConfigError:
        return ConfigError(message, path=f"{key_prefix}{key}" if key else (key_prefix.rstrip(".") or None), source=source)

    if not isinstance(data, Mapping):
        raise fail(f"corpus file must be a mapping, got {type(data).__name__}")
    base = Path(base_dir) if base_dir is not None else Path.cwd()

    def resolve(value: str, key: str) -> Path:
        return resolve_path(value, base, key=f"{key_prefix}{key}", source=source)

    for key in ("code", "language", "source", "audio_root", "audio"):
        if key not in data:
            raise fail("missing required key", key)

    code = data["code"]
    try:
        validate_corpus_code(code)
    except ContractError as exc:
        raise fail(str(exc), "code") from None
    language = data["language"]
    if not isinstance(language, str) or not language.strip():
        raise fail("language must be a non-empty string", "language")
    source_spec = data["source"]
    if not isinstance(source_spec, str) or not source_spec.strip():
        raise fail("source must be a corpus source name or 'pkg.mod:Class' / './file.py:Class'", "source")
    audio_root = data["audio_root"]
    if not isinstance(audio_root, str) or not audio_root.strip():
        raise fail("audio_root must be a path", "audio_root")

    audio = data["audio"]
    if not isinstance(audio, Mapping):
        raise fail("audio must be a mapping {sample_rate, mono}", "audio")
    for key in ("sample_rate", "mono"):
        if key not in audio:
            raise fail("missing required key", f"audio.{key}")
    sr = audio["sample_rate"]
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise fail(f"sample_rate must be a positive integer, got {sr!r}", "audio.sample_rate")
    if not isinstance(audio["mono"], bool):
        raise fail(f"mono must be true or false, got {audio['mono']!r}", "audio.mono")
    unknown_audio = sorted(k for k in audio if k not in {"sample_rate", "mono"})
    if unknown_audio:
        raise fail(f"unknown key(s) {unknown_audio}; allowed: sample_rate, mono", "audio")

    include: tuple[str, ...] | None = None
    if "include" in data:
        inc = data["include"]
        if not isinstance(inc, list) or not inc or not all(isinstance(x, str) and x.strip() for x in inc):
            raise fail("include must be a non-empty list of glob patterns", "include")
        include = tuple(inc)

    file_id = FileIdRule.parse(data["file_id"], "file_id", source) if "file_id" in data else None

    speaker_regex = None
    if "speaker" in data:
        spk = data["speaker"]
        if not isinstance(spk, Mapping) or set(spk) != {"regex"} or not isinstance(spk["regex"], str):
            raise fail("speaker must be a mapping {regex: <pattern with a (?P<speaker>...) group>}", "speaker")
        try:
            speaker_regex = re.compile(spk["regex"])
        except re.error as exc:
            raise fail(f"speaker regex does not compile: {exc}", "speaker.regex") from None
        if "speaker" not in speaker_regex.groupindex:
            raise fail("speaker regex must define a named group (?P<speaker>...)", "speaker.regex")

    metadata_csv = None
    if "metadata_csv" in data:
        md = data["metadata_csv"]
        if not isinstance(md, Mapping):
            raise fail("metadata_csv must be a mapping {path, key, format}", "metadata_csv")
        unknown_md = sorted(k for k in md if k not in _METADATA_KEYS)
        if unknown_md:
            raise fail(f"unknown key(s) {unknown_md}; allowed: {', '.join(_METADATA_KEYS)}", "metadata_csv")
        for key in ("path", "key"):
            if key not in md or not isinstance(md[key], str) or not md[key].strip():
                raise fail(f"'{key}' is required and must be a non-empty string", f"metadata_csv.{key}")
        fmt = md.get("format", "csv")
        if not isinstance(fmt, str) or not fmt.strip():
            raise fail("format must be a METADATA_TABLES registry name or 'pkg.mod:func' / './file.py:func'", "metadata_csv.format")
        max_missing = md.get("max_missing", 0.0)
        if isinstance(max_missing, bool) or not isinstance(max_missing, (int, float)) or not 0.0 <= max_missing <= 1.0:
            raise fail(f"max_missing must be a fraction in [0, 1], got {max_missing!r}", "metadata_csv.max_missing")
        metadata_csv = MetadataCsv(
            path=resolve(md["path"], "metadata_csv.path"),
            key=md["key"],
            format=absolutize_plugin_spec(fmt.strip(), base),  # a ./file.py:parser is relative to the corpus file
            max_missing=float(max_missing),
        )

    filtering = None
    if "filtering" in data and data["filtering"] is not None:
        filtering = _parse_filtering(data["filtering"], fail)

    if SOURCE_FILE_KEY in data:
        raise fail(f"'{SOURCE_FILE_KEY}' is written by 'autosqa run init'; it does not belong in a corpus file", SOURCE_FILE_KEY)
    options = {k: v for k, v in data.items() if k not in CORPUS_KEYS}

    return CorpusConfig(
        code=code,
        language=language,
        # A ./file.py:Class source is relative to the corpus file, not to the working directory.
        source=absolutize_plugin_spec(source_spec.strip(), base),
        audio_root=resolve(audio_root, "audio_root"),
        audio={"sample_rate": sr, "mono": audio["mono"]},
        path=path,
        audio_root_text=audio_root,
        include=include,
        file_id=file_id,
        speaker_regex=speaker_regex,
        metadata_csv=metadata_csv,
        filtering=filtering,
        options=options,
        origin=source,
    )


def _parse_filtering(block: Any, fail: Callable[..., ConfigError]) -> FilteringConfig:
    if not isinstance(block, Mapping):
        raise fail("filtering must be a mapping {labelers: [...], rules: [...]}", "filtering")
    unknown = sorted(k for k in block if k not in {"labelers", "rules"})
    if unknown:
        raise fail(f"unknown key(s) {unknown}; allowed: labelers, rules", "filtering")
    for key in ("labelers", "rules"):
        if key not in block:
            raise fail("missing required key", f"filtering.{key}")
    labelers = block["labelers"]
    if not isinstance(labelers, list) or not all(isinstance(x, str) and x.strip() for x in labelers):
        raise fail("labelers must be a list of labeler step ids (strings)", "filtering.labelers")
    if len(set(labelers)) != len(labelers):
        raise fail("labelers contains duplicates", "filtering.labelers")
    rules = block["rules"]
    if not isinstance(rules, list) or not rules:
        raise fail("rules must be a non-empty list of {rule: <name>, ...params}", "filtering.rules")
    for i, spec in enumerate(rules):
        if not isinstance(spec, Mapping):
            raise fail("each rule must be a mapping {rule: <name>, ...params}", f"filtering.rules[{i}]")
        if "rule" not in spec:
            raise fail("missing required key 'rule'", f"filtering.rules[{i}].rule")
        if not isinstance(spec["rule"], str) or not spec["rule"].strip():
            raise fail("rule must be a registry name, 'pkg.mod:func' or './file.py:func'", f"filtering.rules[{i}].rule")
    return FilteringConfig(labelers=tuple(labelers), rules=tuple(dict(r) for r in rules))


# -- run.yaml integration ---------------------------------------------------------------------


def resolve_run_path(run: RunDir, value: Any, *, key: str) -> Path:
    """A path from ``run.yaml``: environment variables expanded, a relative path taken from the preset directory."""
    path = resolve_path(value, None, key=key, source=str(run.run_yaml))
    return path if path.is_absolute() else run.preset_dir() / path


def absolutize_plugin_specs(value: Any, base: Path) -> Any:
    """``value`` (any nested configuration) with every relative ``./file.py:Symbol`` string made absolute against ``base``."""
    if isinstance(value, dict):
        return {k: absolutize_plugin_specs(v, base) for k, v in value.items()}
    if isinstance(value, list):
        return [absolutize_plugin_specs(v, base) for v in value]
    return absolutize_plugin_spec(value, base)


def corpus_audio_root(run: RunDir, code: str) -> Path:
    """The clean audio root of corpus ``code``: ``corpora.<CODE>.audio_root`` of ``run.yaml``, resolved.

    The ONE place every stage (``corpus scan``, ``inject``, the labelers)
    takes the clean root from, so they cannot disagree; a manifest whose own
    ``audio_root`` differs is refused by ``corpus fetch`` and ``inject``.
    """
    return corpus_config_for_run(run, code).audio_root


def expand_corpus_file(path: str | Path) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    """Load one corpus file for ``run init``: ``(code, corpora entry, filtering block or None)``.

    The file is fully validated (generic keys here, source options by the
    corpus source, so a typo never reaches ``run.yaml``); its code must equal
    the file's stem. The entry is the file's content minus ``filtering``,
    plus ``source_file`` and with ``audio_root`` / ``metadata_csv.path`` and
    every ``./file.py:Symbol`` plug-in spec made absolute (a value naming an
    environment variable is kept as written and expanded when used).
    """
    from autosqa.datagen.corpus.sources.base import get_source  # sources import this module
    from autosqa.datagen.corpus.speakers import METADATA_TABLES

    path = Path(path).expanduser().resolve()
    data = load_yaml(path)
    cfg = parse_corpus_config(data, base_dir=path.parent, source=str(path), path=path)
    if path.stem != cfg.code:
        raise ConfigError(
            f"corpus code '{cfg.code}' does not match the file name (expected {cfg.code}.yaml)", path="code", source=str(path)
        )
    get_source(cfg.source).validate(cfg)
    if cfg.metadata_csv is not None:
        try:
            METADATA_TABLES.get(cfg.metadata_csv.format)
        except RegistryError as exc:
            raise ConfigError(str(exc), path="metadata_csv.format", source=str(path)) from None
    entry: dict[str, Any] = {}
    for key, value in data.items():
        if key == "filtering":
            continue
        entry[key] = absolutize_plugin_specs(copy.deepcopy(value), path.parent)
        if key == "source":
            entry[SOURCE_FILE_KEY] = str(path)
    if not has_env_vars(data["audio_root"]):
        entry["audio_root"] = str(cfg.audio_root.resolve())
    if cfg.metadata_csv is not None and not has_env_vars(data["metadata_csv"]["path"]):
        entry["metadata_csv"] = {**entry["metadata_csv"], "path": str(cfg.metadata_csv.path.resolve())}
    filtering = absolutize_plugin_specs(copy.deepcopy(data["filtering"]), path.parent) if data.get("filtering") is not None else None
    return cfg.code, entry, filtering


def expand_corpora(cfg: dict[str, Any], *, preset_dir: Path, source: str | None = None) -> None:
    """Expand the ``corpora:`` list of a preset into ``corpora.<CODE>`` / ``filtering.<CODE>`` mappings, in place.

    ``cfg`` is the expanded run configuration; ``preset_dir`` is what relative
    entries resolve against. A preset without ``corpora`` is left alone; one
    whose ``corpora`` is already a mapping (a ``run.yaml`` used as a preset)
    is kept as is. Duplicate codes and a preset that carries its own top-level
    ``filtering`` next to a list are errors.
    """
    entries = cfg.get("corpora")
    if entries is None or isinstance(entries, Mapping):
        return
    if not isinstance(entries, list) or not entries or not all(isinstance(e, str) and e.strip() for e in entries):
        raise ConfigError(
            "corpora must be a non-empty list of corpus YAML paths (relative to the preset file)", path="corpora", source=source
        )
    if "filtering" in cfg:
        raise ConfigError(
            "'filtering' is written by 'autosqa run init' from the filtering blocks of the corpus files; "
            "remove it from the preset (or put the rules in the corpus file)",
            path="filtering",
            source=source,
        )
    corpora: dict[str, dict[str, Any]] = {}
    filtering: dict[str, dict[str, Any]] = {}
    origin: dict[str, Path] = {}
    for i, entry in enumerate(entries):
        path = Path(entry).expanduser()
        path = path if path.is_absolute() else preset_dir / path
        if not path.is_file():
            raise ConfigError(f"corpus file not found: {path}", path=f"corpora[{i}]", source=source)
        code, data, filt = expand_corpus_file(path)
        if code in corpora:
            raise ConfigError(
                f"corpus code '{code}' is declared twice ({origin[code]} and {path.resolve()})", path=f"corpora[{i}]", source=source
            )
        corpora[code] = data
        origin[code] = path.resolve()
        if filt is not None:
            filtering[code] = filt
    expanded: dict[str, Any] = {}
    for key, value in cfg.items():
        if key == "corpora":
            expanded["corpora"] = corpora
            if filtering:
                expanded["filtering"] = filtering
        else:
            expanded[key] = value
    cfg.clear()
    cfg.update(expanded)


def run_corpus_codes(run: RunDir) -> list[str]:
    """The corpus codes of ``run.yaml`` (the keys of the expanded ``corpora:`` mapping), in order."""
    corpora = run.config.get("corpora")
    source = str(run.run_yaml)
    if isinstance(corpora, list):
        raise ConfigError(
            "corpora is still a list of files; run.yaml must be written by 'autosqa run init', which expands "
            "every corpus file into corpora.<CODE>",
            path="corpora",
            source=source,
        )
    if not isinstance(corpora, Mapping) or not corpora:
        raise ConfigError("corpora must be a non-empty mapping keyed by corpus code", path="corpora", source=source)
    for code, entry in corpora.items():
        try:
            validate_corpus_code(code)
        except ContractError as exc:
            raise ConfigError(str(exc), path="corpora", source=source) from None
        if not isinstance(entry, Mapping):
            raise ConfigError(f"expected a mapping (an expanded corpus file), got {type(entry).__name__}", path=f"corpora.{code}", source=source)
    return list(corpora)


def corpus_config_for_run(run: RunDir, code: str) -> CorpusConfig:
    """The :class:`CorpusConfig` of ``corpora.<code>`` plus ``filtering.<code>`` of ``run.yaml``."""
    codes = run_corpus_codes(run)
    source = str(run.run_yaml)
    if code not in codes:
        raise ConfigError(f"no corpus with code '{code}' in run.yaml (known: {', '.join(codes)})", path="corpora", source=source)
    entry = dict(run.config.raw["corpora"][code])
    where = f"corpora.{code}"
    source_file = entry.pop(SOURCE_FILE_KEY, None)
    if not isinstance(source_file, str) or not Path(source_file).is_absolute():
        raise ConfigError(
            f"'{SOURCE_FILE_KEY}' must be the absolute path of the corpus file this entry was expanded from "
            "(written by 'autosqa run init')",
            path=f"{where}.{SOURCE_FILE_KEY}",
            source=source,
        )
    if "filtering" in entry:
        raise ConfigError(f"the filtering block of a corpus lives under filtering.{code}, not here", path=f"{where}.filtering", source=source)
    filtering = get_path(run.config.raw, f"filtering.{code}")
    if filtering is not MISSING and filtering is not None:
        entry["filtering"] = filtering
    cfg = parse_corpus_config(entry, base_dir=Path(source_file).parent, source=source, path=Path(source_file), key_prefix=f"{where}.")
    if cfg.code != code:
        raise ConfigError(f"code is '{cfg.code}', but the entry is keyed '{code}'", path=f"{where}.code", source=source)
    cfg.origin = f"{source} ({where})"
    return cfg


def corpus_configs_for_run(run: RunDir) -> list[CorpusConfig]:
    """Every corpus of the run, in ``run.yaml`` order."""
    return [corpus_config_for_run(run, code) for code in run_corpus_codes(run)]
