"""The description stage: an LLM turns each clip's labels into one paragraph of prose.

Steps (``autosqa datagen describe <name>``), each a resumable
:class:`~autosqa.core.step.Step`::

    extract -> describe.seed -> describe.fewshot          (pick the few-shot examples; a person chooses)
    extract -> describe.prompts -> describe.generate -> describe.collect [-> describe.regenerate]
    extract + describe.collect (+ describe.regenerate) -> dataset

``datagen describe audit`` is a command, not a step: it re-checks the final
records and exits 1 on any hit. See ``docs/descriptions.md``.
"""
