"""``describe.prompts``: render and persist the prompt of every clip.

The prompt is what :mod:`autosqa.dimensions.describe` builds: the system text
(with ``{scales}`` expanded), and as the user turn the few-shot prefix followed
by the clip's own ``[Data]`` block, the task text and the ``Output:`` cue. The
three texts are the files named under ``describe.prompts``; the examples are
the JSON file named by ``describe.examples.file`` (``null``: zero-shot). All
four -- and the dimensions file -- are *external files* of this step: edit one
and exactly this step and what follows it become stale.

Record: ``id, system, user, example_ids, skip``. Prompts are always persisted,
so "what did the model see for clip X" is ``grep X steps/describe.prompts/records.jsonl``.

Clips that are themselves examples
----------------------------------
A clip *is* an example when an example carries its id **and** the example's
record renders the same ``[Data]`` block as the clip (an examples file written
for another dataset may reuse ids; such a clip is an ordinary clip, and the
count is printed). With ``describe.examples.exclude_clips: false`` (default)
example clips are described like every other clip -- their own answer is in
their prompt, so expect the model to repeat it. With ``true`` they are not sent
to the model (``skip: "fewshot_example"``, no prompt) and ``describe.collect``
gives them the example's description.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autosqa.core.errors import ConfigError
from autosqa.datagen.describe.base import DescribeStep, strip_bookkeeping
from autosqa.datagen.describe.config import (
    EXAMPLES_DEFAULTS,
    EXAMPLES_SECTION,
    PROMPTS_SECTION,
    examples_path,
    examples_uses_step,
    format_ids,
    load_prompt_texts,
    read_section,
    summary_block,
)
from autosqa.dimensions import build_query, load_fewshot_examples, render_data_block, render_system_prompt

__all__ = ["SKIP_EXAMPLE", "DescribePrompts", "load_examples"]

#: ``skip`` value of a clip that is one of the few-shot examples and is therefore not re-described.
SKIP_EXAMPLE = "fewshot_example"


def load_examples(run) -> tuple[list[dict[str, Any]], Path | None]:
    """The few-shot examples of the run and the file they came from (``([], None)`` for zero-shot)."""
    path = examples_path(run)
    if path is None:
        return [], None
    if not path.is_file():
        if examples_uses_step(run):
            raise ConfigError(
                f"the describe.fewshot step has not written {path.name} yet; run "
                "'autosqa datagen describe fewshot --pick <ids> --use' first",
                path=f"{EXAMPLES_SECTION}.use_step",
            )
        raise ConfigError(
            f"few-shot examples file not found: {path} (pick examples with 'autosqa datagen describe fewshot --pick', "
            "or set the key to null for zero-shot prompts)",
            path=f"{EXAMPLES_SECTION}.file",
        )
    examples = load_fewshot_examples(path)
    ids = [ex["id"] for ex in examples]
    dup = sorted({x for x in ids if ids.count(x) > 1})
    if dup:
        raise ConfigError(f"example id(s) listed twice: {format_ids(dup)}", path=f"{EXAMPLES_SECTION}.file", source=str(path))
    return examples, path


class DescribePrompts(DescribeStep):
    """One prompt per ``extract`` record; see the module docstring."""

    name = "describe.prompts"
    impl_version = 1
    config_section = (PROMPTS_SECTION, EXAMPLES_SECTION)
    inputs = ("extract",)
    batch_size = 2000

    def __init__(self, run, *, instance_id: str | None = None):
        super().__init__(run, instance_id=instance_id)
        cfg = read_section(run, EXAMPLES_SECTION, EXAMPLES_DEFAULTS)
        if not isinstance(cfg["exclude_clips"], bool):
            raise ConfigError(f"expected true or false, got {cfg['exclude_clips']!r}", path=f"{EXAMPLES_SECTION}.exclude_clips")
        self.exclude_clips: bool = cfg["exclude_clips"]
        self.texts = load_prompt_texts(run)
        self.examples, self.examples_file = load_examples(run)
        # Examples from the describe.fewshot step: that step is an input (a re-pick makes this step stale through
        # the graph, and no path into the run directory is written); a hand-made file is an external file instead.
        self.examples_from_step = examples_uses_step(run)
        if self.examples_from_step:
            self.inputs = (*self.inputs, "describe.fewshot")
        self.system = render_system_prompt(self.texts.system, self.dims)
        self._example_blocks = {ex["id"]: render_data_block(ex["record"], self.dims, self.texts.data) for ex in self.examples}
        self._example_ids = [ex["id"] for ex in self.examples]

    def external_files(self) -> dict[str, Path]:
        files = {**super().external_files(), **{f"prompt:{k}": p for k, p in self.texts.paths.items()}}
        if self.examples_file is not None and not self.examples_from_step:
            files["examples"] = self.examples_file
        return files

    def process(self, batch: list[dict]) -> list[dict]:
        self.require_fields(batch, ("id", "events"), step=self.inputs[0])
        outputs = []
        for rec in batch:
            record = strip_bookkeeping(rec)
            is_example = (
                rec["id"] in self._example_blocks
                and render_data_block(record, self.dims, self.texts.data) == self._example_blocks[rec["id"]]
            )
            if is_example and self.exclude_clips:
                outputs.append({"id": rec["id"], "system": None, "user": None, "example_ids": self._example_ids, "skip": SKIP_EXAMPLE})
                continue
            user = build_query(record, self.dims, self.texts.data, self.texts.task, self.examples)
            outputs.append({"id": rec["id"], "system": self.system, "user": user, "example_ids": self._example_ids, "skip": None})
        return outputs

    def finalize(self, records: list[dict]) -> None:
        ids = {rec["id"] for rec in records}
        skipped = [rec["id"] for rec in records if rec["skip"] is not None]
        same_id = [x for x in self._example_ids if x in ids]
        items: list[tuple[str, Any]] = [
            ("system / task / data", " , ".join(str(self.texts.paths[k]) for k in ("system", "task", "data"))),
            ("examples", f"{len(self.examples)} from {self.examples_file}" if self.examples_file else "none (zero-shot)"),
            ("records in / out", f"{len(records)} / {len(records)}"),
            ("prompts rendered", len(records) - len(skipped)),
            ("example clips not re-described", f"{len(skipped)}" + (f": {format_ids(skipped)}" if skipped else "")),
            ("stale progress rows ignored", self.n_stale_ignored),
        ]
        notes = []
        if same_id and not self.exclude_clips:
            notes.append(
                f"{len(same_id)} clip(s) share an id with an example and are described with their own answer in the prompt "
                f"(set {EXAMPLES_SECTION}.exclude_clips: true to keep the example's description instead): {format_ids(same_id)}"
            )
        foreign = [x for x in same_id if x not in skipped] if self.exclude_clips else []
        if foreign:
            notes.append(
                f"{len(foreign)} example id(s) match a clip id but not its data (examples written for another dataset); "
                f"those clips are described normally: {format_ids(foreign)}"
            )
        print(summary_block(self.step_name, items, notes), flush=True)
