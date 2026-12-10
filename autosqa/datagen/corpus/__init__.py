"""Clean corpora: configuration, manifests, sources and the scan / fetch / check steps.

See ``docs/corpus_and_filtering.md`` for the user guide.
"""

from __future__ import annotations

from autosqa.datagen.corpus.config import (
    CorpusConfig,
    corpus_config_for_run,
    corpus_configs_for_run,
    load_corpus_config,
)
from autosqa.datagen.corpus.manifest import ClipRecord, Manifest, read_manifest, write_manifest

__all__ = [
    "ClipRecord",
    "CorpusConfig",
    "Manifest",
    "corpus_config_for_run",
    "corpus_configs_for_run",
    "load_corpus_config",
    "read_manifest",
    "write_manifest",
]
