"""``autosqa datagen noise {fetch,catalog,split,plan}``: the noise-pool sub-commands of the ``datagen`` group."""

from __future__ import annotations

import argparse

from autosqa.core.errors import ConfigError
from autosqa.core.rundir import RunDir

__all__ = ["add_noise_commands"]


def _run(args: argparse.Namespace) -> RunDir:
    run = RunDir(args.run_dir)
    if not run.run_yaml.is_file():
        raise ConfigError(f"no run.yaml in {run.path} (create one with 'autosqa run init')")
    return run


def cmd_noise_fetch(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.noise_prep.catalog import NoiseCatalog

    sources = NoiseCatalog(_run(args)).sources
    names = [s.name for s in sources]
    if args.only:
        unknown = [n for n in args.only if n not in names]
        if unknown:
            raise ConfigError(f"unknown noise source(s) {unknown}; this run declares {names}", path="noise_prep.pool.sources")
    for source in sources:
        if args.only and source.name not in args.only:
            continue
        print(f"== fetch {source.name} -> {source.root} ==")
        try:
            source.fetch()
        except NotImplementedError as exc:  # a source without a downloader says so (NoiseSourceBase.fetch)
            raise ConfigError(str(exc), path="noise_prep.pool.sources") from exc
    return 0


def cmd_noise_catalog(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.noise_prep.catalog import NoiseCatalog

    NoiseCatalog(_run(args)).run(fresh=args.fresh)
    return 0


def cmd_noise_split(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.noise_prep.split import NoiseSplitStep

    NoiseSplitStep(_run(args)).run(fresh=args.fresh)
    return 0


def cmd_noise_plan(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.noise_prep.plan import NoisePlan

    step = NoisePlan(_run(args))
    if args.dry_run:
        step.dry_run()
    else:
        step.run(fresh=args.fresh)
    return 0


def add_noise_commands(datagen_commands: argparse._SubParsersAction) -> None:
    noise = datagen_commands.add_parser("noise", help="noise pool: fetch sources, catalog, split, sampling plan")
    sub = noise.add_subparsers(dest="subcommand", metavar="<subcommand>", required=True)

    fetch = sub.add_parser("fetch", help="download the configured noise sources into their roots (network only)")
    fetch.add_argument("--run", dest="run_dir", required=True, metavar="DIR")
    fetch.add_argument("--only", action="append", metavar="SOURCE", help="fetch only this source name (repeatable)")
    fetch.set_defaults(func=cmd_noise_fetch)

    for name, help_text, func in (
        ("catalog", "read every source, probe and validate the clips -> steps/noise.catalog", cmd_noise_catalog),
        ("split", "assign every catalog clip to train/val/test -> steps/noise.split", cmd_noise_split),
        ("plan", "which noise clip each noisy speech clip gets -> steps/noise.plan", cmd_noise_plan),
    ):
        parser = sub.add_parser(name, help=help_text)
        parser.add_argument("--run", dest="run_dir", required=True, metavar="DIR")
        parser.add_argument("--fresh", action="store_true", help="discard a stale step (and everything downstream) first")
        if name == "plan":
            parser.add_argument("--dry-run", dest="dry_run", action="store_true", help="print the predicted distribution; write nothing")
        parser.set_defaults(func=func)
