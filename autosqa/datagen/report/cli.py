"""``autosqa datagen report``: statistics, figures and the datasheet of a run.

::

    autosqa datagen report --run DIR [--from dataset|extract] [--top N] [--no-figures]

Writes ``<run>/reports/dataset_stats.json``, ``dataset_stats.md``, ``datasheet.md`` and ``figures/*.png``.
Without matplotlib the figures are skipped and the command says so (the tables are complete without them).
"""

from __future__ import annotations

import argparse

from autosqa.core.config import ConfigError
from autosqa.core.io import atomic_write_json, atomic_write_text
from autosqa.core.rundir import RunDir

__all__ = ["add_report_command", "write_report"]


def write_report(run: RunDir, *, source_step: str = "dataset", top: int = 20, figures: bool = True) -> dict:
    """Compute and write every report file; returns ``{"files": [...], "figures_skipped": reason | None}``."""
    import autosqa.builtins  # noqa: F401  (source classes declare their licence; kinds for the dimensions)
    from autosqa.datagen.report.datasheet import count_todos, render_datasheet
    from autosqa.datagen.report.stats import compute_stats, render_markdown

    stats = compute_stats(run, source_step=source_step, top=top)
    out = run.path / "reports"
    files = [out / "dataset_stats.json", out / "dataset_stats.md", out / "datasheet.md"]
    atomic_write_json(files[0], stats)
    atomic_write_text(files[1], render_markdown(stats, title=f"Dataset statistics: {run.config.get('run.name', run.path.name)}"))
    datasheet = render_datasheet(run, stats)
    atomic_write_text(files[2], datasheet)
    skipped = "--no-figures" if not figures else None
    if figures:
        from autosqa.datagen.report.figures import FiguresUnavailable, write_figures

        try:
            files += write_figures(stats, out / "figures")
        except FiguresUnavailable as exc:
            skipped = str(exc)
    return {"files": files, "figures_skipped": skipped, "stats": stats, "todos": count_todos(datasheet)}


def cmd_report(args: argparse.Namespace) -> int:
    run = RunDir(args.run_dir)
    if not run.run_yaml.is_file():
        raise ConfigError(f"no run.yaml in {run.path} (create one with 'autosqa run init')")
    result = write_report(run, source_step=args.source_step, top=args.top, figures=not args.no_figures)
    totals = result["stats"]["totals"]
    print(f"== datagen report ({args.source_step}) ==")
    print(f"  clips {totals['clips']:,}, hours {totals['hours']:,.1f}")
    for path in result["files"]:
        print(f"  wrote {path}")
    if result["figures_skipped"]:
        print(f"  figures skipped: {result['figures_skipped']}")
    print(
        f"  datasheet: {result['todos']} TODO(s) remain -- write the lines starting with 'TODO:' and replace every "
        f"'TODO(<config key>)' (a value run.yaml does not hold) in {run.path / 'reports' / 'datasheet.md'}"
    )
    return 0


def add_report_command(datagen_commands: argparse._SubParsersAction) -> None:
    report = datagen_commands.add_parser("report", help="dataset statistics, figures and a datasheet -> <run>/reports/")
    report.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory (has run.yaml)")
    report.add_argument(
        "--from",
        dest="source_step",
        choices=("dataset", "extract"),
        default="dataset",
        help="records to describe: the final dataset (default) or extract (a run without descriptions)",
    )
    report.add_argument("--top", type=int, default=20, help="labels listed per event dimension before the tail (default 20)")
    report.add_argument("--no-figures", dest="no_figures", action="store_true", help="write the tables and the datasheet only")
    report.set_defaults(func=cmd_report)


