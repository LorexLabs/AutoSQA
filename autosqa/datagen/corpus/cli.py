"""``autosqa datagen corpus {scan,fetch,check}``: the corpus sub-commands, added to the ``datagen`` group."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from autosqa.core.rundir import RunDir

__all__ = ["add_corpus_commands"]


def _codes(run: RunDir, requested: Sequence[str] | None) -> list[str]:
    from autosqa.datagen.corpus.config import corpus_configs_for_run

    known = [cfg.code for cfg in corpus_configs_for_run(run)]
    if not requested:
        return known
    unknown = [c for c in requested if c not in known]
    if unknown:
        from autosqa.core.errors import ConfigError

        raise ConfigError(f"unknown corpus code(s) {unknown}; run.yaml declares {known}", path="corpora")
    return list(requested)


def cmd_corpus_scan(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.corpus.scan import CorpusScanStep

    run = RunDir(args.run_dir)
    for code in _codes(run, args.corpus):
        CorpusScanStep(run, instance_id=code).run(fresh=args.fresh)
    return 0


def cmd_corpus_fetch(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.corpus.fetch import CorpusFetchStep

    run = RunDir(args.run_dir)
    for code in _codes(run, args.corpus):
        CorpusFetchStep(run, instance_id=code).run(fresh=args.fresh)
    return 0


def cmd_corpus_check(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.corpus.check import check_run
    from autosqa.datagen.labeling.runner import labeler_check_for_run

    run = RunDir(args.run_dir)
    report = check_run(run, labeler_check=labeler_check_for_run(run))
    print(report.render())
    return 0 if report.ok else 1


def add_corpus_commands(datagen_commands: argparse._SubParsersAction) -> None:
    corpus = datagen_commands.add_parser("corpus", help="scan, fetch and check the clean corpora of a run")
    sub = corpus.add_subparsers(dest="subcommand", metavar="<subcommand>", required=True)

    scan = sub.add_parser("scan", help="scan each corpus into records and write manifests/<CODE>[.scan].json")
    scan.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory (has run.yaml)")
    scan.add_argument("--corpus", action="append", metavar="CODE", help="corpus code (repeatable; default: all)")
    scan.add_argument("--fresh", action="store_true", help="discard a stale step and everything downstream")
    scan.set_defaults(func=cmd_corpus_scan)

    fetch = sub.add_parser("fetch", help="materialise the audio of manifests/<CODE>.json and verify every file")
    fetch.add_argument("--run", dest="run_dir", required=True, metavar="DIR")
    fetch.add_argument("--corpus", action="append", metavar="CODE", help="corpus code (repeatable; default: all)")
    fetch.add_argument("--fresh", action="store_true", help="discard a stale step and everything downstream")
    fetch.set_defaults(func=cmd_corpus_fetch)

    check = sub.add_parser("check", help="preflight: every dimension source resolvable from the manifests and the configured labelers")
    check.add_argument("--run", dest="run_dir", required=True, metavar="DIR")
    check.set_defaults(func=cmd_corpus_check)
