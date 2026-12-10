"""Training data: chat rows built from the dataset records, ready for ms-swift.

Four steps (``autosqa data build`` runs them in order) and one command:

``data.stage1`` (:mod:`autosqa.data.build`)
    one row per (clip, stage-1 dimension), from ``extract``;
``data.stage2`` (:mod:`autosqa.data.build`)
    one row per clip for the stage-2 text dimension, from ``dataset``;
``data.replay`` (:mod:`autosqa.data.replay`)
    the stage-2 training mix: stage-2 train rows + hours of stage-1 train rows per task;
``data.val_small`` (:mod:`autosqa.data.val_small`)
    fixed subsets of the val rows for the evaluation during training;
``autosqa data export`` (:mod:`autosqa.data.export`)
    the row files with absolute audio paths, in the layout the training recipe reads.

The row layout is in :mod:`autosqa.data.rows`; the guide is ``docs/training_data.md``.
"""
