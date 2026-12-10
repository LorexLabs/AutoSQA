"""The one-block summary every corpus / filtering step prints when it finishes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

__all__ = ["print_summary", "summary_block"]


def summary_block(title: str, items: Sequence[tuple[str, Any]], notes: Sequence[str] = ()) -> str:
    width = max((len(k) for k, _ in items), default=0)
    lines = [f"== {title} =="]
    lines.extend(f"  {k:<{width}}  {v}" for k, v in items)
    lines.extend(f"  - {n}" for n in notes)
    return "\n".join(lines)


def print_summary(title: str, items: Sequence[tuple[str, Any]], notes: Sequence[str] = ()) -> None:
    print(summary_block(title, items, notes), flush=True)
