"""``noise.split``: assign every catalog clip to ``train``/``val``/``test``.

Configuration::

    noise_prep:
      split: {use: random_by_clip, ratios: [0.8, 0.1, 0.1], seed: 42}   # the step's own section

``use`` names a ``NOISE_SPLITS`` strategy (built-in: ``random_by_clip``);
any further key is passed to its ``assign()``. One record per
clip: ``{clip_id, split}``; ``split.csv`` is written next to ``records.jsonl``.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError, ContractError
from autosqa.core.ids import SPLITS
from autosqa.core.io import atomic_open
from autosqa.core.step import Step
from autosqa.datagen.noise_prep.catalog import clip_from_record
from autosqa.datagen.noise_prep.config import (
    SPLIT_SECTION,
    format_ids,
    print_summary,
    require_key,
    require_ratios,
)
from autosqa.datagen.noise_prep.registry import NOISE_SPLITS

__all__ = ["SPLIT_CSV", "NoiseSplitStep", "split_config"]

SPLIT_CSV = "split.csv"


def split_config(cfg: dict[str, Any]) -> tuple[str, tuple[float, ...], int, dict[str, Any]]:
    """``(use, ratios, seed, extra_params)`` of the ``noise_prep.split`` section."""
    where = SPLIT_SECTION
    if not cfg:
        raise ConfigError("missing required section", path=where)
    use = require_key(cfg, "use", where=where, type_=str)
    ratios = require_ratios(cfg, where=where)
    seed = require_key(cfg, "seed", where=where, type_=int)
    params = {k: v for k, v in cfg.items() if k not in ("use", "ratios", "seed")}
    return use, ratios, seed, params


class NoiseSplitStep(Step):
    """Whole-set step: the strategy sees every clip at once (a group split needs that)."""

    name = "noise.split"
    config_section = SPLIT_SECTION
    inputs = ("noise.catalog",)
    key_field = "clip_id"
    batch_size = 0

    def process(self, batch: list[dict]) -> list[dict]:
        use, ratios, seed, params = split_config(self.cfg)
        strategy = NOISE_SPLITS.get(use)()
        clips = [clip_from_record(rec) for rec in batch]
        try:
            assignment = strategy.assign(clips, ratios=ratios, seed=seed, **params)
        except TypeError as exc:
            raise ConfigError(f"split '{use}' does not accept these parameters: {exc}", path=SPLIT_SECTION) from exc
        missing = [c.clip_id for c in clips if c.clip_id not in assignment]
        if missing:
            raise ContractError(f"split '{use}' returned no split for {len(missing)} clip(s): {format_ids(missing)}")
        bad = [f"{c.clip_id} -> {assignment[c.clip_id]!r}" for c in clips if assignment[c.clip_id] not in SPLITS]
        if bad:
            raise ContractError(f"split '{use}' returned split names outside {SPLITS}: {format_ids(bad)}")
        self._labels = {c.clip_id: c.label for c in clips}
        return [{"clip_id": c.clip_id, "split": assignment[c.clip_id]} for c in clips]

    def outputs(self) -> dict[str, Path]:
        return {"split_csv": self.step_dir / SPLIT_CSV}

    def finalize(self, records: list[dict]) -> None:
        write_split_csv(self.step_dir / SPLIT_CSV, records)
        counts = Counter(r["split"] for r in records)
        n = len(records)
        per_label: dict[str, Counter[str]] = defaultdict(Counter)
        labels = getattr(self, "_labels", None)
        if labels is None:  # finalize() re-run without process(): read the labels from the catalog
            labels = {rec["clip_id"]: rec["label"] for rec in self.rundir.iter_records("noise.catalog")}
        for r in records:
            per_label[labels.get(r["clip_id"], "?")][r["split"]] += 1
        zero_train = sorted(label for label, c in per_label.items() if c["train"] == 0)
        lines = [
            f"records in: {n}  out: {n}",
            f"stale progress rows ignored: {self.n_stale_ignored}",
            "  ".join(f"{s}={counts[s]} ({100.0 * counts[s] / max(n, 1):.1f}%)" for s in SPLITS),
            f"labels with zero train clips: {len(zero_train)}" + (f": {format_ids(zero_train, 10)}" if zero_train else ""),
            f"wrote {self.step_dir / SPLIT_CSV}",
        ]
        print_summary(self.step_name, lines)


def write_split_csv(path: Path, records: list[dict]) -> None:
    with atomic_open(path, "w", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["clip_id", "split"])
        for rec in records:
            writer.writerow([rec["clip_id"], rec["split"]])
