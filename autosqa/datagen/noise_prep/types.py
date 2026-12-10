"""Data types and protocols of the noise pool.

Everything the generic steps exchange is defined here: a :class:`NoiseClip`
(what a source yields), a :class:`SpeechClip` (what the plan draws for), a
:class:`PlanRow` (what a sampler returns) and the four extension protocols.
A user implementation only has to satisfy the protocol; it is referenced from
YAML by a registered name or by the ``./my_noise.py:Class`` spelling.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from autosqa.core.config import resolve_path
from autosqa.core.errors import ConfigError

__all__ = [
    "NoiseClip",
    "NoiseSampler",
    "NoiseSource",
    "NoiseSourceBase",
    "NoiseSplit",
    "PlanRow",
    "SourceContext",
    "SpeechClip",
]


@dataclass(frozen=True)
class NoiseClip:
    """One clip of the noise pool, as read by a source (metadata only).

    ``path`` is relative to the source root. ``label`` is the label string the
    label space canonicalises; ``category`` (a coarse family), ``group_id``
    (clips that must never straddle a split: takes of one recording) and
    ``label_id`` (a stable id behind the label, e.g. an ontology node) are
    optional. ``extra`` is passed through to the catalog untouched.
    """

    clip_id: str
    path: str
    label: str
    category: str | None = None
    group_id: str | None = None
    label_id: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SpeechClip:
    """A speech clip that will receive noise: corpus code and file id."""

    code: str
    file_id: str

    @property
    def sample_id(self) -> str:
        return f"{self.code}:{self.file_id}"


@dataclass(frozen=True)
class PlanRow:
    """One assignment made by a sampler."""

    sample_id: str
    speech_split: str
    noise_clip_id: str


@dataclass(frozen=True)
class SourceContext:
    """What a source may need besides its own YAML entry.

    ``run_dir``
        Source roots are relative to it (unless absolute); a root may name an
        environment variable, expanded when the source is built.
    ``config_dir``
        Files named in the configuration (label tables, ontologies) are
        relative to the configuration file, i.e. to this directory.
    ``section``
        The whole ``noise_prep.pool`` section, read-only, for keys that several
        sources share (the AudioSet sources read ``ontology`` and
        ``remove_branch_mids`` from here).
    ``where``
        Dotted path of the source entry, for error messages.
    """

    run_dir: Path
    config_dir: Path
    section: Mapping[str, Any]
    where: str

    def resolve_root(self, entry: Mapping[str, Any]) -> Path:
        """The source's ``root``: ``${VAR}`` expanded at use (``root: ${NOISE_ROOT}/FSD50K``), relative to the run directory."""
        root = entry.get("root")
        if not isinstance(root, str) or not root.strip():
            raise ConfigError("every noise source needs a 'root' directory", path=f"{self.where}.root")
        return resolve_path(root, self.run_dir, key=f"{self.where}.root")

    def config_path(self, value: Any, key: str) -> Path:
        """Resolve a path from the ``noise_prep.pool`` section relative to the configuration file."""
        if not isinstance(value, str) or not value.strip():
            raise ConfigError("expected a file path", path=f"noise_prep.pool.{key}")
        return resolve_path(value, self.config_dir, key=f"noise_prep.pool.{key}")


@runtime_checkable
class NoiseSource(Protocol):
    """Where labelled clips come from. Registered in ``NOISE_SOURCES``.

    A registered source is a class with ``from_config(entry, ctx)``; the
    instance exposes ``name``, ``root``, :meth:`clips` (metadata only, no
    audio decoding) and optionally :meth:`fetch` and :meth:`external_files`.
    """

    name: str
    root: Path

    def clips(self) -> Iterable[NoiseClip]:
        """Yield every clip; ``path`` relative to ``root``."""

    def fetch(self) -> None:
        """Download the source into ``root``."""

    def external_files(self) -> dict[str, Path]:
        """Metadata files read by :meth:`clips` (label CSVs...), fingerprinted by the catalog step."""


class NoiseSourceBase:
    """Convenience base class: ``fetch()`` explains that it is not available, ``external_files()`` is empty.

    ``notes`` is a list of summary lines a source may fill in during
    :meth:`clips` (how many clips a filter dropped, ...); the catalog step
    prints them in its summary block.
    """

    name: str = ""

    def __init__(self, root: Path, *, name: str | None = None):
        self.root = Path(root)
        if name:
            self.name = name
        if not self.name:
            raise ConfigError(f"{type(self).__name__} has no name")
        self.notes: list[str] = []

    @classmethod
    def from_config(cls, entry: Mapping[str, Any], ctx: SourceContext) -> NoiseSourceBase:
        raise NotImplementedError(f"{cls.__name__} must implement from_config(entry, ctx)")

    def clips(self) -> Iterable[NoiseClip]:
        raise NotImplementedError(f"{type(self).__name__} must implement clips()")

    def fetch(self) -> None:
        raise NotImplementedError(
            f"noise source '{self.name}' cannot download itself: put the audio files and the label "
            f"table under {self.root} yourself, then run 'autosqa datagen noise catalog'"
        )

    def external_files(self) -> dict[str, Path]:
        return {}


@runtime_checkable
class NoiseSplit(Protocol):
    """How catalog clips are assigned to ``train``/``val``/``test``. Registered in ``NOISE_SPLITS``.

    The step instantiates the registered class without arguments and calls
    :meth:`assign` once with every catalog clip. ``ratios`` are in
    :data:`autosqa.core.ids.SPLITS` order; extra keys of the ``split:``
    section are passed as keyword arguments.
    """

    def assign(self, clips: Sequence[NoiseClip], *, ratios: Sequence[float], seed: int) -> Mapping[str, str]:
        """``{clip_id: split}`` for every clip."""


@runtime_checkable
class NoiseSampler(Protocol):
    """Which noise clip each speech clip gets. Registered in ``NOISE_SAMPLERS``.

    ``pools[split][label]`` lists the noise clips of that canonical label
    available to that split; ``demand[split]`` lists the speech clips of that
    split that receive noise. Extra keys of the ``sampling:`` section are
    passed as keyword arguments. Must return exactly one row per speech clip.
    """

    def plan(
        self,
        pools: Mapping[str, Mapping[str, Sequence[NoiseClip]]],
        demand: Mapping[str, Sequence[SpeechClip]],
        *,
        rng: random.Random,
    ) -> Sequence[PlanRow]:
        """One :class:`PlanRow` per speech clip in ``demand``."""
