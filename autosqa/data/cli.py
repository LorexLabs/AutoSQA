"""``autosqa data <command>``: build the training rows and export them for training.

::

    autosqa data build     --run DIR [--fresh]      # stage1, stage2, replay, val-small (the ones the dimensions allow)
    autosqa data stage1    --run DIR [--fresh]      # steps/data.stage1/{train,val,test}.jsonl
    autosqa data stage2    --run DIR [--fresh]      # steps/data.stage2/{train,val,test}.jsonl
    autosqa data replay    --run DIR [--fresh]      # steps/data.replay/train.jsonl (stage-2 training mix)
    autosqa data val-small --run DIR [--fresh]      # steps/data.val_small/{stage1,stage2}.jsonl
    autosqa data export    --run DIR [--out DIR] [--audio-root DIR]   # absolute audio paths, training layout
"""

from __future__ import annotations

import argparse

from autosqa.core.config import ConfigError
from autosqa.core.rundir import RunDir

__all__ = ["add_data_commands"]


def _run(args: argparse.Namespace) -> RunDir:
    run = RunDir(args.run_dir)
    if not run.run_yaml.is_file():
        raise ConfigError(f"no run.yaml in {run.path} (create one with 'autosqa run init')")
    return run


def _steps():
    from autosqa.data.build import Stage1Rows, Stage2Rows
    from autosqa.data.replay import ReplayMix
    from autosqa.data.val_small import ValSmall

    return {"stage1": Stage1Rows, "stage2": Stage2Rows, "replay": ReplayMix, "val-small": ValSmall}


def _report(state) -> None:
    print(f"{state.step}: {state.status}, {state.n_records if state.n_records is not None else '-'} record(s)")


def cmd_step(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401

    _report(_steps()[args.command](_run(args)).run(fresh=args.fresh))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.describe.config import run_dimensions

    run = _run(args)
    steps = _steps()
    has_stage2 = any(d.stage == 2 for d in run_dimensions(run))
    order = ["stage1", "stage2", "replay", "val-small"] if has_stage2 else ["stage1", "val-small"]
    if not has_stage2:
        print("no stage-2 dimension is declared: building stage-1 rows only (no data.stage2, no data.replay)")
    for name in order:
        _report(steps[name](run).run(fresh=args.fresh))
    print(f"next: autosqa data export --run {run.path}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from autosqa.data.export import export_rows

    export_rows(_run(args), args.out, audio_root=args.audio_root)
    return 0


def add_data_commands(groups: argparse._SubParsersAction) -> None:
    data = groups.add_parser("data", help="training rows: build them from the dataset records, export them for training")
    sub = data.add_subparsers(dest="command", metavar="<command>", required=True)
    commands = (
        ("build", "run stage1, stage2, replay and val-small in order", cmd_build),
        ("stage1", "one row per (clip, stage-1 dimension) -> steps/data.stage1", cmd_step),
        ("stage2", "one row per clip for the stage-2 text dimension -> steps/data.stage2", cmd_step),
        ("replay", "stage-2 train rows + data.replay.hours_per_task hours of stage-1 rows per task -> steps/data.replay", cmd_step),
        ("val-small", "fixed subsets of the val rows for in-training evaluation -> steps/data.val_small", cmd_step),
    )
    for name, help_text, func in commands:
        parser = sub.add_parser(name, help=help_text)
        parser.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory (has run.yaml)")
        parser.add_argument("--fresh", action="store_true", help="discard a stale step (and everything downstream) first")
        parser.set_defaults(func=func)
    export = sub.add_parser("export", help="write the row files with absolute audio paths in the training layout")
    export.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory (has run.yaml)")
    export.add_argument("--out", metavar="DIR", help="output directory (default: <run>/export)")
    export.add_argument(
        "--audio-root",
        dest="audio_root",
        metavar="DIR",
        help="directory that stands in for the run directory when the audio paths are made absolute (a staged copy)",
    )
    export.set_defaults(func=cmd_export)
