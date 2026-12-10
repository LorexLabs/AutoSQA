"""Registries of the noise pool's pluggable strategies.

``NOISE_SOURCES`` and ``LABEL_SPACES`` live in :mod:`autosqa.core.registry`
(they are shared with the rest of the pipeline: a label space is also what a
dimensions file names); the two registries below are specific to noise
preparation. Each accepts the usual three spellings (``name``,
``pkg.mod:Symbol``, ``./file.py:Symbol``).

``NOISE_SPLITS``
    Classes satisfying :class:`~autosqa.datagen.noise_prep.types.NoiseSplit`.
``NOISE_SAMPLERS``
    Classes satisfying :class:`~autosqa.datagen.noise_prep.types.NoiseSampler`.
``LABEL_SPACES``
    Factories ``(cfg, *, base_dir, catalog_labels) -> LabelSpace``: ``cfg`` is
    the ``label_space:`` mapping without ``use``, ``base_dir`` the directory
    configuration paths are relative to, ``catalog_labels`` the distinct
    catalog labels (for spaces that take their vocabulary from the data).
    A factory declares ``file_keys``, the keys of ``cfg`` that name files
    (``flat.file_keys == ("table",)``), so that the generic code can
    fingerprint them without knowing the space.
"""

from __future__ import annotations

from typing import Any

from autosqa.core.registry import LABEL_SPACES, NOISE_SOURCES, Registry

__all__ = ["LABEL_SPACES", "NOISE_SAMPLERS", "NOISE_SOURCES", "NOISE_SPLITS"]

NOISE_SPLITS: Registry[Any] = Registry("noise_split")
NOISE_SAMPLERS: Registry[Any] = Registry("noise_sampler")
