"""Evaluation: score a model's answers with the rules of the dimensions file.

* :mod:`autosqa.eval.answers`     -- reading an answer per dimension kind (scalar, categorical, event, text);
* :mod:`autosqa.eval.scoring`     -- the metric blocks (PCC / SRCC / MAE, accuracy, event P / R / F1 / IoU / type);
* :mod:`autosqa.eval.indomain`    -- test rows vs their reference answers;
* :mod:`autosqa.eval.ood`         -- predictions on another dataset vs its own ratings;
* :mod:`autosqa.eval.faithfulness` -- labels recovered from descriptions vs references or direct answers;
* :mod:`autosqa.eval.rows`        -- row / prediction files and the ``swift infer`` converter.

The command line is ``autosqa eval ...`` (:mod:`autosqa.eval.cli`); see ``docs/evaluation.md``.
"""
