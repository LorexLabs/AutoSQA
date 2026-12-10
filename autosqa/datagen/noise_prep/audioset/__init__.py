"""Optional AudioSet-flavoured noise pool: FSD50K / ESC-50 / UrbanSound8K + their label space.

This is the *example* the ``autosqa_1k`` preset uses; nothing in the generic
noise-preparation modules imports it. It adds

* ``NOISE_SOURCES``: ``fsd50k``, ``esc50``, ``urbansound8k`` (:mod:`.sources`) --
  clips labelled with AudioSet ontology nodes, the Speech branch removed;
* ``LABEL_SPACES``: ``audioset_leaves`` (the ontology nodes of a table, alias
  folding, exact relation only) in :mod:`.label_spaces`;
* :mod:`.ontology`, the AudioSet ontology helpers.

The AudioSet ontology (Gemmeke et al., 2017; https://github.com/audioset/ontology)
is licensed CC BY-SA 4.0 and is not shipped with this package: ``autosqa datagen
noise fetch`` downloads the file of a pinned commit and checks its SHA-256
(:func:`.fetch.fetch_ontology`).
"""
