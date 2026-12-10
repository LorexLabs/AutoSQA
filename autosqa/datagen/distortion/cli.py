"""``autosqa datagen inject {run,verify,list,trim-stats}``: the injection sub-commands of the ``datagen`` group."""

from __future__ import annotations

import argparse
import json

from autosqa.core.errors import ConfigError
from autosqa.core.rundir import RunDir

__all__ = ["add_inject_commands", "parse_shard"]


def _run(args: argparse.Namespace) -> RunDir:
    run = RunDir(args.run_dir)
    if not run.run_yaml.is_file():
        raise ConfigError(f"no run.yaml in {run.path} (create one with 'autosqa run init')")
    return run


def parse_shard(text: str) -> tuple[int, int]:
    """``"i/n"`` -> ``(i, n)`` with ``0 <= i < n``."""
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected i/n (for example 0/4), got {text!r}") from None
    if count < 1 or not 0 <= index < count:
        raise argparse.ArgumentTypeError(f"expected i/n with 0 <= i < n, got {text!r}")
    return index, count


def cmd_inject_run(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.distortion.inject import Inject, default_workers

    workers = args.workers if args.workers is not None else default_workers()
    step = Inject(_run(args), workers=workers, plugins=getattr(args, "plugins", None) or ())
    try:
        step.run(fresh=args.fresh, shard=args.shard)
    finally:
        step.close()
    if args.shard is not None:
        print(
            f"shard {args.shard[0]}/{args.shard[1]} done; when every shard has finished, run "
            "'autosqa datagen inject run' once more without --shard to merge them"
        )
    return 0


def cmd_inject_verify(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.distortion.verify import format_report, verify_inject

    report = verify_inject(_run(args))
    print(format_report(report))
    return 0 if report["ok"] else 1


def cmd_inject_list(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.core.registry import DISTORTIONS, PLACEMENTS
    from autosqa.datagen.distortion.base import describe_class

    def show(value: object) -> str:
        return json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value

    print("distortions (use: <name>; the label written into the data is the class's 'name'):")
    for key in DISTORTIONS.names():
        info = describe_class(DISTORTIONS.get(key))
        print(f"  {key}   span {show(info['span'])}   length {info['length']}   -- {info['doc']}")
        for param, default in info["params"].items():
            print(f"      {param}: {show(default)}")
    print("placements (noise.placement.use):")
    for key in PLACEMENTS.names():
        info = describe_class(PLACEMENTS.get(key))
        print(f"  {key}   -- {info['doc']}")
        for param, default in info["params"].items():
            print(f"      {param}: {show(default)}")
    if args.run_dir:
        from autosqa.datagen.distortion.inject import Inject

        step = Inject(_run(args))
        s = step.settings
        print(f"enabled in {args.run_dir}:")
        print("  cells: " + ", ".join(f"{k} {v}" for k, v in s.cells.items()))
        if s.noise_enabled:
            print(f"  placement: {show(s.placement)}   snr_db {list(s.snr_db or ())}   gate {s.snr_gate_rel_db} dB")
        for dist in step.engine.distortions:
            print(f"  distortion '{dist.name}': span {show(dist.span)}, {show(dist.params)}")
    return 0


def cmd_inject_trim_stats(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.distortion.trim_stats import DEFAULT_PADS, DEFAULT_REL_DBS, format_table, trim_stats

    report = trim_stats(
        _run(args),
        n=args.n,
        seed=args.seed,
        rel_dbs=args.rel_db or DEFAULT_REL_DBS,
        pads=args.pad if args.pad is not None else DEFAULT_PADS,
        measure_rel_db=args.measure_rel_db,
    )
    print(format_table(report))
    return 0


def add_inject_commands(datagen_commands: argparse._SubParsersAction) -> None:
    inject = datagen_commands.add_parser("inject", help="mix noise, apply distortions, write the degraded audio; verify it")
    sub = inject.add_subparsers(dest="subcommand", metavar="<subcommand>", required=True)

    run = sub.add_parser("run", help="manifests + noise plan -> steps/inject (records.jsonl + audio/<CODE>/<clip_id>.flac)")
    run.add_argument("--run", dest="run_dir", required=True, metavar="DIR")
    run.add_argument("--fresh", action="store_true", help="discard a stale step (and everything downstream) first")
    run.add_argument("--workers", type=int, default=None, metavar="N", help="worker processes (default: usable CPUs - 2)")
    run.add_argument("--shard", type=parse_shard, default=None, metavar="i/n", help="process only every n-th clip (multi-node runs)")
    run.set_defaults(func=cmd_inject_run)

    verify = sub.add_parser("verify", help="check the injected events against the gates of inject.verify; exit 1 on failure")
    verify.add_argument("--run", dest="run_dir", required=True, metavar="DIR")
    verify.set_defaults(func=cmd_inject_verify)

    listing = sub.add_parser("list", help="registered distortions and placements with their parameters (and what a run enables)")
    listing.add_argument("--run", dest="run_dir", default=None, metavar="DIR")
    listing.set_defaults(func=cmd_inject_list)

    stats = sub.add_parser("trim-stats", help="what a grid of trimming settings would inject (leading/trailing quiet time, active ratio)")
    stats.add_argument("--run", dest="run_dir", required=True, metavar="DIR")
    stats.add_argument("--n", type=int, default=2000, metavar="N", help="plan rows to sample (default 2000)")
    stats.add_argument("--seed", type=int, default=0, help="seed of the sample (default 0)")
    stats.add_argument("--rel-db", dest="rel_db", type=float, nargs="+", metavar="DB", help="trim_rel_db values of the grid")
    stats.add_argument("--pad", type=float, nargs="+", metavar="SEC", help="trim_pad values of the grid")
    stats.add_argument("--measure-rel-db", dest="measure_rel_db", type=float, default=-40.0, metavar="DB", help="yardstick for 'quiet' (default -40)")
    stats.set_defaults(func=cmd_inject_trim_stats)
