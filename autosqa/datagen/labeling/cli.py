"""``autosqa datagen label``: run the configured labelers, or list the registered ones.

``label run`` (default ``--on degraded``) runs every labeler of the run's
``labelers:`` mapping on the injector output (step ``inject`` unless
``--input-step`` says otherwise), each as its own resumable step
``steps/label.<id>``. ``--on clean`` runs, for every corpus with a
``filtering:`` block (or those named with ``--corpus``), the labelers that
block lists -- or ``--only`` -- on the scanned corpus (``corpus.scan@<CODE>``),
as ``steps/label.<id>@<CODE>``, which ``datagen filter select`` then joins.
Before a degraded run the dimensions file of the run (when there is one) is
checked against what the configured labelers provide.

``label extract`` runs the ``extract`` step (:mod:`autosqa.datagen.labeling.extract`):
one record per clip, a field per stage-1 dimension. ``label qc`` is a check, not
a step (:mod:`autosqa.datagen.labeling.qc`): it reads ``steps/extract``, writes
``reports/label_qc.json``, prints the table and exits 1 when a gate fails.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autosqa.core.rundir import RunDir

__all__ = ["add_label_commands"]


def _preflight(run: RunDir, cfgs: list[dict]) -> None:
    """Every dimension sourced from a labeler must be provided by a configured labeler with the right kind."""
    from autosqa.core.config import ConfigError
    from autosqa.datagen.corpus.config import resolve_run_path
    from autosqa.datagen.labeling.runner import labeler_classes_from_run, labeler_problems
    from autosqa.dimensions.loader import load_dimensions

    dims_value = run.config.get("dimensions")
    if dims_value is None:
        print("preflight: run.yaml declares no dimensions; skipping the provides check")
        return
    dims = load_dimensions(resolve_run_path(run, dims_value, key="dimensions"))
    providers = labeler_classes_from_run(run)  # every configured labeler, not only the ones selected now
    problems = labeler_problems(run, dims)
    if problems:
        raise ConfigError(
            "the dimensions file and the configured labelers do not agree:\n  - " + "\n  - ".join(problems),
            path="labelers",
            source=str(run.run_yaml),
        )
    print(f"preflight: {len(dims)} dimension(s) checked against {len(providers)} configured labeler(s): ok")


def _default_labelers(run: RunDir, cfgs: list[dict]) -> tuple[list[dict], list[tuple[str, str]]]:
    """The entries some stage-1 dimension reads (the rule ``extract`` uses), and ``(id, why)`` for the rest.

    A labeler that only ranks the clean corpus (``dnsmos`` in the shipped preset) or only audits the audio is
    configured but read by no dimension: running it on the whole degraded set would be hours of unneeded
    scoring, so it is skipped unless ``--all`` or ``--only ID`` asks for it.
    """
    from autosqa.core.config import ConfigError
    from autosqa.datagen.corpus.config import resolve_run_path
    from autosqa.datagen.labeling.base import NON_LABELER_PRODUCERS
    from autosqa.dimensions.loader import load_dimensions

    dims_value = run.config.get("dimensions")
    if dims_value is None:
        raise ConfigError(
            "run.yaml declares no 'dimensions', so the labelers to run cannot be derived from them; pass --all "
            "(every entry of labelers:) or --only ID",
            path="dimensions",
            source=str(run.run_yaml),
        )
    dims = load_dimensions(resolve_run_path(run, dims_value, key="dimensions"))
    readers = {str(spec.producer) for spec in dims if spec.stage == 1 and spec.producer not in NON_LABELER_PRODUCERS | {None}}
    keep = [cfg for cfg in cfgs if cfg["id"] in readers]
    skipped = [(cfg["id"], "no stage-1 dimension reads it; pass --all or --only " + cfg["id"]) for cfg in cfgs if cfg["id"] not in readers]
    if not keep:
        raise ConfigError(
            f"no stage-1 dimension reads any of the configured labelers {[c['id'] for c in cfgs]}; pass --all or --only ID",
            path="labelers",
            source=str(run.run_yaml),
        )
    return keep, skipped


def cmd_label_run(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.core.config import ConfigError
    from autosqa.datagen.labeling.runner import labeler_configs_from_run, run_labelers

    run = RunDir(args.run_dir)
    if args.on == "degraded":
        if args.corpus:
            raise ConfigError("--corpus applies to --on clean only")
        if args.only and args.all:
            raise ConfigError("--only and --all exclude each other")
        cfgs = labeler_configs_from_run(run, only=args.only)
        _preflight(run, cfgs)
        skipped: list[tuple[str, str]] = []
        if not args.only and not args.all:
            cfgs, skipped = _default_labelers(run, cfgs)
        inputs = (args.input_step,) if args.input_step else None
        states = run_labelers(
            run, cfgs, on="degraded", inputs=inputs, device=args.device, fresh=args.fresh, max_error_rate=args.max_error_rate
        )
        for state in states:
            print(f"{state.step}: {state.status}, {state.n_records} record(s)")
        for iid, why in skipped:
            print(f"label.{iid}: skipped ({why})")
        return 0

    from autosqa.datagen.corpus.config import corpus_configs_for_run

    if args.input_step:
        raise ConfigError("--input-step applies to --on degraded only (clean runs read corpus.scan@<CODE>)")
    configs = {cfg.code: cfg for cfg in corpus_configs_for_run(run)}
    codes = list(args.corpus) if args.corpus else [c for c, cfg in configs.items() if cfg.filtering is not None]
    unknown = [c for c in codes if c not in configs]
    if unknown:
        raise ConfigError(f"unknown corpus code(s) {unknown}; run.yaml declares {list(configs)}", path="corpora")
    if not codes:
        print("no corpus in run.yaml has a filtering block and no --corpus was given; nothing to label")
        return 0
    for code in codes:
        corpus = configs[code]
        if args.only:
            ids = list(args.only)
        elif corpus.filtering is not None:
            ids = list(corpus.filtering.labelers)
        else:
            raise ConfigError(f"corpus {code} has no filtering block; pass --only <labeler id> to choose what to run", path="corpora")
        cfgs = labeler_configs_from_run(run, only=ids)
        root = Path(corpus.audio_root)
        if not root.is_absolute():
            root = corpus.base_dir / root
        states = run_labelers(
            run,
            cfgs,
            on="clean",
            inputs=(f"corpus.scan@{code}",),
            audio_root=root,
            instance_suffix=f"@{code}",
            device=args.device,
            fresh=args.fresh,
            max_error_rate=args.max_error_rate,
        )
        for state in states:
            print(f"{state.step}: {state.status}, {state.n_records} record(s)")
    return 0


def cmd_label_extract(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.labeling.extract import Extract

    state = Extract(RunDir(args.run_dir)).run(fresh=args.fresh)
    print(f"{state.step}: {state.status}, {state.n_records} record(s)")
    return 0


def cmd_label_qc(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.datagen.labeling.qc import run_qc

    report = run_qc(RunDir(args.run_dir))
    print(report.render())
    print(f"report: {report.path}")
    return 0 if report.ok else 1


def cmd_label_list(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401
    from autosqa.core.registry import LABELERS
    from autosqa.datagen.labeling.base import Labeler

    for name in LABELERS.names():
        cls = LABELERS.get(name)
        if not (isinstance(cls, type) and issubclass(cls, Labeler)):
            continue
        provides = ", ".join(f"{f}:{k}" for f, k in cls.provides.items()) or "(set by its configuration: provides_for)"
        keys = ", ".join(sorted(cls.config_keys)) or "-"
        print(f"{name}\n  requires: {', '.join(sorted(cls.requires))}\n  provides: {provides}\n  keys:     {keys}")
    return 0


def add_label_commands(datagen_commands: argparse._SubParsersAction) -> None:
    label = datagen_commands.add_parser("label", help="run expert-model labelers (one resumable step per labeler)")
    sub = label.add_subparsers(dest="subcommand", metavar="<subcommand>", required=True)

    run = sub.add_parser("run", help="run the labelers of run.yaml on the injector output (or on the clean corpora)")
    run.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory (has run.yaml)")
    run.add_argument("--on", choices=("degraded", "clean"), default="degraded", help="what to label (default: degraded)")
    run.add_argument(
        "--only", action="append", metavar="ID",
        help="labeler instance id to run (repeatable; default: the labelers some stage-1 dimension reads)",
    )
    run.add_argument("--all", action="store_true", help="run every entry of labelers:, including those no dimension reads")
    run.add_argument("--corpus", action="append", metavar="CODE", help="--on clean: corpus code (repeatable; default: every corpus with a filtering block)")
    run.add_argument("--input-step", metavar="STEP", help="--on degraded: upstream step to read (default: inject)")
    run.add_argument("--device", metavar="DEV", help="torch / ONNX device, e.g. cuda:0 or cpu (default: cuda when available)")
    run.add_argument("--fresh", action="store_true", help="discard a stale step and everything downstream")
    run.add_argument(
        "--max-error-rate", type=float, metavar="FRACTION", help="override labelers.<id>.max_error_rate for this run only (not fingerprinted)"
    )
    run.set_defaults(func=cmd_label_run)

    extract = sub.add_parser("extract", help="join inject + the label steps into one record per clip (step 'extract')")
    extract.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory (has run.yaml)")
    extract.add_argument("--fresh", action="store_true", help="discard a stale step and everything downstream")
    extract.set_defaults(func=cmd_label_extract)

    qc = sub.add_parser("qc", help="check the extracted labels (distributions, ranges, score separation); exit 1 on a failed gate")
    qc.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory (has run.yaml)")
    qc.set_defaults(func=cmd_label_qc)

    lst = sub.add_parser("list", help="list the registered labelers with what they require, provide and accept")
    lst.set_defaults(func=cmd_label_list)
