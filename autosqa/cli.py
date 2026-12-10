"""Command-line entry point: ``autosqa [--plugins P ...] <group> <command> ...``.

Groups: ``run`` (``init``, ``status``, ``verify``); ``datagen``, to which each
``autosqa.datagen`` sub-package adds its own sub-commands (``datagen noise ...``);
``data`` (training rows, :mod:`autosqa.data.cli`); ``eval`` (scoring,
:mod:`autosqa.eval.cli`).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

import autosqa
from autosqa.core.config import RUN_YAML, ConfigError, expand_run_config, load_yaml
from autosqa.core.errors import AutoSQAError
from autosqa.core.io import atomic_write_text
from autosqa.core.rundir import RunDir
from autosqa.data.cli import add_data_commands
from autosqa.datagen.corpus.cli import add_corpus_commands
from autosqa.datagen.corpus.config import absolutize_plugin_specs, expand_corpora
from autosqa.datagen.describe.cli import add_describe_commands
from autosqa.datagen.distortion.cli import add_inject_commands
from autosqa.datagen.filtering.cli import add_filter_commands
from autosqa.datagen.labeling.cli import add_label_commands
from autosqa.datagen.noise_prep.cli import add_noise_commands
from autosqa.datagen.report.cli import add_report_command
from autosqa.eval.cli import add_eval_commands

__all__ = ["build_parser", "main", "resolve_preset"]



def presets_dir() -> Path:
    """``configs/presets`` of a source checkout (the package's parent directory)."""
    return Path(autosqa.__file__).resolve().parent.parent / "configs" / "presets"


def resolve_preset(spec: str) -> Path:
    """A preset is a YAML file path, or a bare name looked up in ``configs/presets/<name>.yaml``."""
    path = Path(spec).expanduser()
    if path.is_file():
        return path
    if "/" not in spec and not spec.endswith((".yaml", ".yml")):
        candidate = presets_dir() / f"{spec}.yaml"
        if candidate.is_file():
            return candidate
        raise ConfigError(f"unknown preset '{spec}': no file {spec} and no {candidate}")
    raise ConfigError(f"preset file not found: {spec}")


# -- commands ---------------------------------------------------------------------


def cmd_run_init(args: argparse.Namespace) -> int:
    import autosqa.builtins  # noqa: F401  (corpus sources validate their options during the expansion)

    run_dir = Path(args.run_dir)
    target = run_dir / RUN_YAML
    if target.exists() and not args.force:
        print(f"error: {target} already exists; pass --force to overwrite it", file=sys.stderr)
        return 1
    # Absolute paths in the provenance: every config-relative path is later resolved against the preset's
    # directory, whatever the current directory is by then (RunDir.preset_dir()).
    preset_path = resolve_preset(args.preset).resolve()
    preset = load_yaml(preset_path)
    expanded = expand_run_config(preset, args.overrides, preset_path=str(preset_path))
    # Plug-in files spelled relative to the preset (`use: ./my_plugins.py:Cls`) are made absolute, like the other
    # config-relative paths, so a run continued from another working directory finds them. Values naming an
    # environment variable are left as written (expanded when used).
    expanded = absolutize_plugin_specs(expanded, preset_path.parent)
    expand_corpora(expanded, preset_dir=preset_path.parent, source=str(preset_path))
    expanded["run"].setdefault("name", run_dir.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Written by 'autosqa run init' from {preset_path}. Fully expanded: steps read only this file.\n"
        "# Editing a section makes the steps that read it STALE (see 'autosqa run status').\n"
        "# corpora.<CODE> / filtering.<CODE> are copies of the corpus files: edit them here, or re-run\n"
        "# 'autosqa run init --force' after editing the files.\n"
    )
    atomic_write_text(target, header + yaml.safe_dump(expanded, sort_keys=False, allow_unicode=True))
    print(f"wrote {target}")
    return 0


def _table(rows: list[list[str]], header: list[str]) -> str:
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths[:-1]) + "  {}"
    return "\n".join(fmt.format(*r) for r in [header, *rows])


def cmd_run_status(args: argparse.Namespace) -> int:
    run = RunDir(args.run_dir)
    if not run.run_yaml.is_file():
        print(f"error: {run.run_yaml} not found", file=sys.stderr)
        return 1
    rows = []
    for st in run.status():
        rows.append(
            [
                st.step,
                st.status,
                "-" if st.n_records is None else str(st.n_records),
                st.fingerprint[:12] or "-",
                f"STALE: {st.stale_reason}" if st.stale else "-",
            ]
        )
    if not rows:
        print(f"{run.path}: no steps yet")
        return 0
    print(_table(rows, ["STEP", "STATUS", "RECORDS", "FINGERPRINT", "STALE"]))
    return 0


def cmd_run_verify(args: argparse.Namespace) -> int:
    run = RunDir(args.run_dir)
    if not run.run_yaml.is_file():
        print(f"error: {run.run_yaml} not found", file=sys.stderr)
        return 1
    audio_hash_fn = None
    if args.audio:
        from autosqa.core.audio import audio_hash_file as audio_hash_fn
    results = run.verify(audio=args.audio, audio_hash_fn=audio_hash_fn)
    failed = 0
    for res in results:
        if res.ok:
            print(f"{res.step}: ok")
        else:
            failed += 1
            print(f"{res.step}: FAILED")
            for problem in res.problems:
                print(f"    {problem}")
    if not results:
        print(f"{run.path}: no steps yet")
    return 1 if failed else 0


# -- parser ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autosqa", description="An extensible speech-quality dataset pipeline.")
    parser.add_argument("--version", action="version", version=f"autosqa {autosqa.__version__}")
    parser.add_argument(
        "--plugins",
        metavar="PATH",
        action="append",
        default=[],
        help="plugin directory, .py file or dotted module to import before running the command (repeatable)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug-level logging")
    groups = parser.add_subparsers(dest="group", metavar="<group>", required=True)

    run = groups.add_parser("run", help="create and inspect run directories")
    commands = run.add_subparsers(dest="command", metavar="<command>", required=True)

    init = commands.add_parser("init", help="write a fully expanded run.yaml into a new run directory")
    init.add_argument("--preset", required=True, metavar="NAME_OR_PATH", help="preset YAML (path or configs/presets name)")
    init.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="override key.path=value"
    )
    init.add_argument("--run", dest="run_dir", required=True, metavar="DIR", help="run directory to create")
    init.add_argument("--force", action="store_true", help="overwrite an existing run.yaml")
    init.set_defaults(func=cmd_run_init)

    status = commands.add_parser("status", help="show every step with its status, record count, fingerprint and STALE flag")
    status.add_argument("run_dir", metavar="DIR")
    status.set_defaults(func=cmd_run_status)

    verify = commands.add_parser("verify", help="recompute the records.jsonl checksums against the sidecars")
    verify.add_argument("run_dir", metavar="DIR")
    verify.add_argument("--audio", action="store_true", help="also re-hash the audio files named by the records")
    verify.set_defaults(func=cmd_run_verify)

    datagen = groups.add_parser("datagen", help="dataset generation stages")
    datagen_commands = datagen.add_subparsers(dest="command", metavar="<command>", required=True)
    # One hook per datagen sub-package; each adds its own sub-command group.
    add_noise_commands(datagen_commands)
    add_corpus_commands(datagen_commands)
    add_filter_commands(datagen_commands)
    add_inject_commands(datagen_commands)
    add_label_commands(datagen_commands)
    add_describe_commands(datagen_commands)  # `datagen describe ...` and `datagen dataset`
    add_report_command(datagen_commands)  # `datagen report`: statistics, figures, datasheet

    add_data_commands(groups)  # `data build|stage1|stage2|replay|val-small|export`
    add_eval_commands(groups)  # `eval convert|indomain|ood|faithfulness`
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        if args.plugins:
            from autosqa.core.registry import load_plugins

            load_plugins(args.plugins)
        return args.func(args)
    except AutoSQAError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
