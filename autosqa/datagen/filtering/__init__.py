"""Clean-corpus filtering: selection rules (``SELECT_RULES``) and the ``filtering.select`` step.

Scoring is done by labelers (``steps/label.<id>@<CODE>/records.jsonl``); this package
only joins those scores onto the scanned manifest and applies an ordered rule chain.
See ``docs/corpus_and_filtering.md``.
"""
