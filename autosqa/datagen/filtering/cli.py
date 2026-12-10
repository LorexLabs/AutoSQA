"""``autosqa datagen filter select``: the filtering sub-command, added to the ``datagen`` group."""

from __future__ import annotations

import argparse

from autosqa.core.rundir import RunDir

__all__ = ["add_filter_commands"]


def cmd_filter_select(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.core.errors import ConfigError
    from autosqa.datagen.corpus.config import corpus_configs_for_run
    from autosqa.datagen.filtering.select import FilterSelectStep

    run = RunDir(args.run_dir)
    configs = {cfg.code: cfg for cfg in corpus_configs_for_run(run)}
    codes = list(args.corpus) if args.corpus else [c for c, cfg in configs.items() if cfg.filtering is not None]
    unknown = [c for c in codes if c not in configs]
    if unknown:
        raise ConfigError(f"unknown corpus code(s) {unknown}; run.yaml declares {list(configs)}", path="corpora")
    if not codes:
        print("no corpus in run.yaml has a filtering block; nothing to select")
        return 0
    for code in codes:
        FilterSelectStep(run, instance_id=code, corpus=configs[code]).run(fresh=args.fresh)
    return 0


def add_filter_commands(datagen_commands: argparse._SubParsersAction) -> None:
    flt = datagen_commands.add_parser("filter", help="select clips of the clean corpora with the rule chain")
    sub = flt.add_subparsers(dest="subcommand", metavar="<subcommand>", required=True)

    select = sub.add_parser("select", help="join scan + labeler records, apply filtering.rules, write manifests/<CODE>.json")
    select.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory (has run.yaml)")
    select.add_argument("--corpus", action="append", metavar="CODE", help="corpus code (repeatable; default: every corpus with a filtering block)")
    select.add_argument("--fresh", action="store_true", help="discard a stale step and everything downstream")
    select.set_defaults(func=cmd_filter_select)
