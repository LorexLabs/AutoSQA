"""Remove reasoning residue from a model response.

The describer runs with thinking disabled, but a chat template may still emit
an empty ``<think></think>`` pair, and a reasoning model behind an
OpenAI-compatible endpoint may put its reasoning in front of the answer.

:func:`strip_think` removes every empty ``<think></think>`` pair, then keeps
what follows the first ``</think>`` that is left (a response without that tag
is kept whole) and strips surrounding whitespace. An *opening* tag without
its closing tag cannot be cleaned -- the model ran out of tokens while
reasoning, so there is no answer in the text -- and is reported by
:func:`has_think_residue` so that the caller can reject the response.
"""

from __future__ import annotations

import re

__all__ = ["has_think_residue", "strip_think"]

_CLOSE = "</think>"
_EMPTY_PAIR = re.compile(r"<think>\s*</think>\s*")
_ANY_TAG = re.compile(r"</?think>")


def strip_think(text: str | None) -> str:
    """The answer part of ``text``: empty pairs removed, then whatever follows the first ``</think>``, stripped."""
    text = _EMPTY_PAIR.sub("", text or "")
    if _CLOSE in text:
        text = text.split(_CLOSE, 1)[1]
    return text.strip()


def has_think_residue(text: str | None) -> bool:
    """True when a ``<think>`` or ``</think>`` tag is still present (after :func:`strip_think`: an unclosed block)."""
    return bool(_ANY_TAG.search(text or ""))
