"""``autosqa data export``: the row files with absolute audio paths, in the layout the training recipe reads.

The ``data.*`` steps keep audio paths relative to the run directory, so a run
can be copied or moved without becoming wrong. ms-swift does not resolve a
relative audio path, so before training the rows are exported::

    autosqa data export --run runs/autosqa_1k                       # -> runs/autosqa_1k/export/
    autosqa data export --run runs/autosqa_1k --out /data/sqa_train --audio-root /local_ssd/run

Layout (exactly these files; the stage-2 ones only when the dimensions declare a stage-2 dimension)::

    <out>/stage1/{train,val,test}.jsonl        data.stage1
    <out>/stage1/val_small.jsonl               data.val_small, subset stage1
    <out>/stage2/{train,val,test}.jsonl        data.stage2
    <out>/stage2_replay/train.jsonl            data.replay
    <out>/stage2_replay/val_small.jsonl        data.val_small, subset stage2
    <out>/export.json                          what was exported from where, with checksums

The files are written into a new temporary directory next to ``<out>``, which
then replaces ``<out>``: no file of an earlier export survives, and an
interrupted export leaves the previous one untouched. A ``<out>`` that exists,
is not empty and holds no ``export.json`` is not an earlier export and is
refused (nothing is deleted).

Each audio path becomes ``os.path.abspath(<audio root>/<audio_path>)``; the
audio root is the run directory unless ``--audio-root`` names a copy of it
(for example the run's ``steps/inject/audio`` staged on a node-local disk:
pass the directory that plays the role of the run directory). ``abspath`` and
not ``resolve``: a symbolic link into a staging area stays a link, so the
files remain valid on another node that stages to the same path.

Fail loud: every step of the layout must be built, complete and not STALE
(otherwise the error names each step and the command to run), and every audio
file must exist under the audio root; otherwise nothing is written and the
offending files are listed. Moving the run afterwards makes the export point at
the old place: export again (it takes seconds per million rows).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from autosqa.core.errors import ContractError, StaleUpstreamError
from autosqa.core.hashing import sha256_file
from autosqa.core.io import atomic_write_json
from autosqa.core.rundir import RunDir, utc_now
from autosqa.data.build import rows_file
from autosqa.data.rows import SPLITS, dump_row, row_audio, with_audio
from autosqa.datagen.describe.config import format_ids, summary_block

__all__ = ["EXPORT_FILE", "LAYOUT", "export_rows"]

EXPORT_FILE = "export.json"

#: (step, row file of the step, exported path relative to the output directory), in export order.
LAYOUT: tuple[tuple[str, str, str], ...] = (
    *((("data.stage1", split, f"stage1/{split}.jsonl")) for split in SPLITS),
    ("data.val_small", "stage1", "stage1/val_small.jsonl"),
    *((("data.stage2", split, f"stage2/{split}.jsonl")) for split in SPLITS),
    ("data.replay", "train", "stage2_replay/train.jsonl"),
    ("data.val_small", "stage2", "stage2_replay/val_small.jsonl"),
)


def _layout(has_stage2: bool) -> list[tuple[str, str, str]]:
    """The exported files; without a stage-2 dimension only the stage-1 ones."""
    if has_stage2:
        return list(LAYOUT)
    return [entry for entry in LAYOUT if entry[2].startswith("stage1/")]


def _check_steps(run: RunDir, steps: list[str]) -> None:
    """Every step must be built, complete and up to date; otherwise one error naming each step and the command."""
    problems = {step: why for step in steps if (why := run.unusable_reason(step)) is not None}
    if not problems:
        return
    fresh = " --fresh" if any(why.startswith("STALE") for why in problems.values()) else ""
    lines = "\n  - ".join(f"{step}: {why}" for step, why in problems.items())
    raise StaleUpstreamError(
        "data export",
        ", ".join(problems),
        f"the export needs every one of {steps} built and up to date (nothing was exported):\n  - {lines}\n"
        f"Run: autosqa data build --run {run.path}{fresh}",
    )


def _check_out(out: Path) -> None:
    if out.exists() and (not out.is_dir() or (any(out.iterdir()) and not (out / EXPORT_FILE).is_file())):
        raise ContractError(
            f"{out} exists and is not an earlier export (no {EXPORT_FILE}); the export replaces its output directory "
            "as a whole, so give an empty or new --out"
        )


def export_rows(run: RunDir, out_dir: str | Path | None = None, *, audio_root: str | Path | None = None) -> dict[str, Any]:
    """Write the exported files (see the module docstring) and return the content of ``export.json``."""
    import autosqa.builtins  # noqa: F401  (the dimensions file may name built-in label spaces)
    from autosqa.datagen.describe.config import run_dimensions

    out = Path(os.path.abspath(out_dir if out_dir is not None else run.path / "export"))
    root = os.path.abspath(audio_root if audio_root is not None else run.path)
    layout = _layout(any(d.stage == 2 for d in run_dimensions(run)))
    _check_steps(run, list(dict.fromkeys(step for step, _, _ in layout)))
    _check_out(out)

    plan: list[tuple[str, Path, str]] = []
    for step, name, target in layout:
        source = rows_file(run, step, name)
        if not source.is_file():
            raise ContractError(f"{step} is complete but its file {source} is missing; re-run the step")
        plan.append((step, source, target))

    # First pass: every audio file must exist before anything is written.
    seen: dict[str, bool] = {}
    missing: list[str] = []
    for _, source, _ in plan:
        for row in _rows(source):
            path = _absolute(root, row_audio(row), source)
            if path not in seen:
                seen[path] = os.path.isfile(path)
                if not seen[path]:
                    missing.append(path)
    if missing:
        raise ContractError(
            f"{len(missing)} audio file(s) do not exist under the audio root {root} (nothing was exported): {format_ids(missing)}"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.new-", dir=out.parent))
    try:
        files: dict[str, Any] = {}
        for step, source, target in plan:
            path = staging / target
            path.parent.mkdir(parents=True, exist_ok=True)
            n = 0
            with open(path, "w", encoding="utf-8") as fh:
                for row in _rows(source):
                    fh.write(dump_row(with_audio(row, _absolute(root, row_audio(row), source))))
                    fh.write("\n")
                    n += 1
            files[target] = {
                "step": step,
                "source": run.relativize(source),
                "source_sha256": sha256_file(source),
                "rows": n,
                "sha256": sha256_file(path),
            }
        manifest = {
            "run": os.path.abspath(run.path),
            "audio_root": root,
            "exported_at": utc_now(),
            "files": files,
        }
        atomic_write_json(staging / EXPORT_FILE, manifest)
        _swap(staging, out)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    items: list[tuple[str, Any]] = [("audio root", root), ("audio files", len(seen))]
    items += [(target, f"{meta['rows']} rows  <- {meta['step']}") for target, meta in files.items()]
    items.append(("manifest", str(out / EXPORT_FILE)))
    print(summary_block(f"data export -> {out}", items), flush=True)
    return manifest


def _swap(staging: Path, out: Path) -> None:
    """Make ``staging`` the directory ``out``; an earlier ``out`` is removed only once the new one is in place."""
    if not out.exists():
        os.replace(staging, out)
        return
    old = Path(tempfile.mkdtemp(prefix=f".{out.name}.old-", dir=out.parent))
    old.rmdir()
    os.replace(out, old)
    try:
        os.replace(staging, out)
    except OSError:
        os.replace(old, out)  # put the earlier export back
        raise
    shutil.rmtree(old)


def _rows(path: Path):
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ContractError(f"{path}: line {n} is not valid JSON: {exc}") from exc


def _absolute(root: str, audio: str, source: Path) -> str:
    if os.path.isabs(audio):
        raise ContractError(f"{source}: row audio path {audio!r} is absolute; the data.* steps write paths relative to the run")
    return os.path.abspath(os.path.join(root, audio))

