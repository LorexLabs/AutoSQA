"""Noise pool preparation: labelled clips -> catalog -> split -> sampling plan.

The core of this package needs only a *labelled noise pool*: audio clips, each
with a label string and optionally a category, a group id (clips that must
stay in one split) and a label id. Where the clips come from, what the labels
mean and how they are sampled are all pluggable:

``NOISE_SOURCES`` (:mod:`autosqa.core.registry`)
    How clips and their labels are read. Built-in ``csv_dir`` (a directory plus
    a CSV) is the reference implementation to copy.
``NOISE_SPLITS`` (:mod:`autosqa.datagen.noise_prep.registry`)
    How clips are assigned to train/val/test. Built-in ``random_by_clip`` (a
    stable hash of the clip id).
``NOISE_SAMPLERS``
    Which noise clip each speech clip receives. Built-in ``balanced_sqrt``.
``LABEL_SPACES``
    What a label string *is*: canonical spelling, category, relation between
    two labels. Built-in ``flat`` (a table, or the distinct catalog labels).

Three steps (:class:`~autosqa.core.step.Step` subclasses) tie them together:
``noise.catalog`` (:mod:`.catalog`), ``noise.split`` (:mod:`.split`) and
``noise.plan`` (:mod:`.plan`); each writes ``records.jsonl`` plus a human CSV
and reads its own subtree of the ``noise_prep`` section (``pool``, ``split``,
``plan``), so that a change to the sampler never invalidates the catalog.
The optional :mod:`.audioset` sub-package adds the FSD50K / ESC-50 /
UrbanSound8K sources and two AudioSet label spaces used by the example preset;
nothing in this package imports it. See ``docs/noise_pool.md``.
"""
