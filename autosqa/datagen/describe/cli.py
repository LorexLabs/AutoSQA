"""``autosqa datagen describe <step>`` and ``autosqa datagen dataset``.

::

    autosqa datagen describe seed       --run DIR [--fresh] [--device DEV] [--retry-failed]
    autosqa datagen describe fewshot    --run DIR [--fresh] [--pick ID,ID,...] [--use]
    autosqa datagen describe prompts    --run DIR [--fresh]
    autosqa datagen describe generate   --run DIR [--fresh] [--shard i/n] [--device DEV] [--retry-failed]
    autosqa datagen describe collect    --run DIR [--fresh]          # exits 1 when the dropped share is above the gate
    autosqa datagen describe regenerate --run DIR [--fresh] [--shard i/n] [--device DEV] [--retry-failed]
    autosqa datagen describe audit      --run DIR                    # a check: writes reports/describe_audit.json, exits 1 on a hit
    autosqa datagen dataset             --run DIR [--fresh]

``fewshot --pick`` writes ``describe.fewshot.pick`` into ``run.yaml`` and recomputes the (cheap, model-free) step;
``--use`` also points ``describe.examples.file`` at the examples file the step writes.
"""

from __future__ import annotations

import argparse
import json

from autosqa.core.config import ConfigError
from autosqa.core.rundir import RunDir

__all__ = ["add_describe_commands", "parse_shard"]


def _run(args: argparse.Namespace) -> RunDir:
    run = RunDir(args.run_dir)
    if not run.run_yaml.is_file():
        raise ConfigError(f"no run.yaml in {run.path} (create one with 'autosqa run init')")
    return run


def parse_shard(text: str | None) -> tuple[int, int] | None:
    """``"i/n"`` -> ``(i, n)`` with ``0 <= i < n``."""
    if text is None:
        return None
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError:
        raise ConfigError(f"--shard must look like i/n (for example 0/4), got {text!r}") from None
    if count < 1 or not 0 <= index < count:
        raise ConfigError(f"--shard i/n needs 0 <= i < n, got {text!r}")
    return index, count


def _report(state) -> None:
    print(f"{state.step}: {state.status}, {state.n_records if state.n_records is not None else '-'} record(s)")


def _generating(step, args: argparse.Namespace) -> int:
    shard = parse_shard(getattr(args, "shard", None))
    state = step.run(fresh=args.fresh, device=args.device, shard=shard, retry_failed=args.retry_failed)
    _report(state)
    if shard is not None:
        print(f"shard {shard[0]}/{shard[1]} done; run the command once more without --shard to merge the shards")
    return 0


def cmd_seed(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.describe.seed import DescribeSeed

    return _generating(DescribeSeed(_run(args)), args)


def cmd_fewshot(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.describe.config import EXAMPLES_SECTION, FEWSHOT_SECTION, update_run_yaml
    from autosqa.datagen.describe.fewshot import EXAMPLES_FILE, DescribeFewshot

    run = _run(args)
    fresh = args.fresh
    if args.use and not args.pick:
        raise ConfigError("--use needs --pick (it makes the picked examples the run's few-shot examples)")
    if args.pick:
        ids = [x.strip() for x in args.pick.split(",") if x.strip()]
        if not ids:
            raise ConfigError("--pick needs a comma-separated list of seed ids")
        changes: dict = {f"{FEWSHOT_SECTION}.pick": ids}
        examples_file = run.step_dir(DescribeFewshot.name) / EXAMPLES_FILE
        if args.use:
            # Never a path into the run directory: the examples come from the describe.fewshot STEP, which the
            # prompt/collect/regenerate steps then take as an input (stale through the graph, relocatable run).
            changes[f"{EXAMPLES_SECTION}.use_step"] = True
            changes[f"{EXAMPLES_SECTION}.file"] = None
        update_run_yaml(run, changes)
        print(f"wrote {FEWSHOT_SECTION}.pick = {ids} into {run.run_yaml}")
        fresh = True  # the pick is part of this step's configuration; recomputing it needs no model
    state = DescribeFewshot(run).run(fresh=fresh)
    _report(state)
    if args.pick and args.use:
        print(
            f"wrote {EXAMPLES_SECTION}.use_step = true (file = null): 'describe prompts' now reads {DescribeFewshot.name} "
            f"({examples_file.name}) as an input and is stale until re-run with --fresh"
        )
    elif args.pick:
        print(f"to use the picked examples set {EXAMPLES_SECTION}.use_step: true (file: null) in {run.run_yaml}, or repeat the command with --use")
    return 0


def cmd_prompts(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.describe.prompts import DescribePrompts

    _report(DescribePrompts(_run(args)).run(fresh=args.fresh))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.describe.generate import DescribeGenerate

    return _generating(DescribeGenerate(_run(args)), args)


def cmd_collect(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.describe.collect import REPORT_FILE, DescribeCollect

    step = DescribeCollect(_run(args))
    _report(step.run(fresh=args.fresh))
    report = json.loads((step.step_dir / REPORT_FILE).read_text(encoding="utf-8"))
    # Against the limit in force NOW (a gate is not fingerprinted, so the report may predate an edit of it).
    if float(report["dropped_share"]) > step.max_dropped:
        print(
            f"describe.collect: dropped share {report['dropped_share']:.4%} is above describe.collect.max_dropped = "
            f"{step.max_dropped:.4%} (see {step.step_dir / REPORT_FILE})"
        )
        return 1
    return 0


def cmd_regenerate(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.describe.regenerate import DescribeRegenerate

    return _generating(DescribeRegenerate(_run(args)), args)


def cmd_audit(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.describe.audit import run_audit

    report = run_audit(_run(args))
    print(report.render())
    print(f"report: {report.path}")
    return 0 if report.ok else 1


def cmd_dataset(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.describe.dataset import DatasetStep

    _report(DatasetStep(_run(args)).run(fresh=args.fresh))
    return 0


def add_describe_commands(datagen_commands: argparse._SubParsersAction) -> None:
    describe = datagen_commands.add_parser("describe", help="LLM descriptions: seed, few-shot pick, prompts, generate, collect, audit")
    sub = describe.add_subparsers(dest="subcommand", metavar="<subcommand>", required=True)
    steps = (
        ("seed", "zero-shot descriptions of a stratified sample -> steps/describe.seed", cmd_seed, True, False),
        ("fewshot", "filter + rank the seeds, write the shortlist; --pick writes the examples file -> steps/describe.fewshot", cmd_fewshot, False, False),
        ("prompts", "render and persist the prompt of every clip -> steps/describe.prompts", cmd_prompts, False, False),
        ("generate", "send the prompts to describe.backend, keep the raw answers -> steps/describe.generate", cmd_generate, True, True),
        ("collect", "clean, repair run-ons, validate; list every drop -> steps/describe.collect", cmd_collect, False, False),
        ("regenerate", "ask again, with a corrective paragraph, for the clips collect dropped -> steps/describe.regenerate", cmd_regenerate, True, True),
    )
    for name, help_text, func, generating, shardable in steps:
        parser = sub.add_parser(name, help=help_text)
        parser.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory (has run.yaml)")
        parser.add_argument("--fresh", action="store_true", help="discard a stale step (and everything downstream) first")
        if generating:
            parser.add_argument("--device", metavar="DEV", help="device for backends that place the model themselves (e.g. cuda:0, cpu)")
            parser.add_argument(
                "--retry-failed", dest="retry_failed", action="store_true", help="also ask again for the failed requests of a COMPLETE step"
            )
        if shardable:
            parser.add_argument("--shard", metavar="i/n", help="process records with index %% n == i only (one GPU per shard); merge by running without --shard")
        if name == "fewshot":
            parser.add_argument("--pick", metavar="ID,ID,...", help="the seeds a person chose: written to describe.fewshot.pick in run.yaml")
            parser.add_argument("--use", action="store_true", help="with --pick: also point describe.examples.file at the written examples file")
        parser.set_defaults(func=func)

    audit = sub.add_parser("audit", help="re-check the final descriptions (leak, run-on, example overlap); exit 1 on a hit")
    audit.add_argument("--run", dest="run_dir", required=True, metavar="DIR")
    audit.set_defaults(func=cmd_audit)

    dataset = datagen_commands.add_parser("dataset", help="join extract with the final descriptions -> steps/dataset")
    dataset.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory (has run.yaml)")
    dataset.add_argument("--fresh", action="store_true", help="discard a stale step (and everything downstream) first")
    dataset.set_defaults(func=cmd_dataset)
