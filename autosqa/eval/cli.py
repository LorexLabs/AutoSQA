"""``autosqa eval <command>``: score a model's answers.

::

    autosqa eval convert      --rows ROWS --swift RESULT --out PRED
    autosqa eval indomain     --dimensions DIMS --rows ROWS... --pred PRED... --out DIR
    autosqa eval ood          --dimensions DIMS --set NAME PRED TABLE [--set ...] --out DIR
    autosqa eval faithfulness --dimensions DIMS --rows ROWS... --extractions FILE [--pred PRED...] --out DIR

Each scoring command writes ``<DIR>/<command>.json`` (every number, unrounded)
and ``<DIR>/<command>.md`` (the tables, three decimals) and prints the tables.
See ``docs/evaluation.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autosqa.core.io import atomic_write_text

__all__ = ["add_eval_commands"]


def _dims(path: str):
    import autosqa.builtins  # noqa: F401  (dimensions may name built-in label spaces and parsers)
    from autosqa.dimensions import load_dimensions

    return load_dimensions(path)


def _rows(paths):
    from autosqa.eval.rows import read_jsonl

    out = []
    for p in paths:
        out.extend(read_jsonl(p))
    return out


def _write(out_dir: str, name: str, result: dict, md: str) -> None:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_text(d / f"{name}.json", json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    atomic_write_text(d / f"{name}.md", md)
    print(md)
    print(f"wrote {d / name}.json and .md")


def cmd_convert(args: argparse.Namespace) -> int:
    from autosqa.eval.rows import from_swift, read_jsonl, write_jsonl

    preds = from_swift(read_jsonl(args.rows), read_jsonl(args.swift))
    n = write_jsonl(args.out, preds)
    print(f"wrote {n} prediction(s) to {args.out}")
    return 0


def cmd_indomain(args: argparse.Namespace) -> int:
    from autosqa.eval.indomain import evaluate
    from autosqa.eval.scoring import tables_md

    dims = _dims(args.dimensions)
    result = evaluate(dims, _rows(args.rows), _rows(args.pred))
    _write(args.out, "indomain", result, tables_md(f"In-domain ({result['rows']} rows)", result["dimensions"], dims))
    return 0


def cmd_ood(args: argparse.Namespace) -> int:
    from autosqa.eval.ood import evaluate_ratings, ood_table_md, read_reference_table
    from autosqa.eval.rows import read_jsonl

    dims = _dims(args.dimensions)
    results = {}
    for name, pred, table in args.sets:
        if name in results:
            raise SystemExit(f"error: dataset name {name!r} given twice")
        results[name] = evaluate_ratings(dims, read_jsonl(pred), read_reference_table(table, dims))
    _write(args.out, "ood", results, ood_table_md(results, dims))
    return 0


def cmd_faithfulness(args: argparse.Namespace) -> int:
    from autosqa.eval.faithfulness import evaluate_faithfulness
    from autosqa.eval.rows import read_jsonl
    from autosqa.eval.scoring import tables_md

    dims = _dims(args.dimensions)
    preds = _rows(args.pred) if args.pred else None
    result = evaluate_faithfulness(dims, _rows(args.rows), read_jsonl(args.extractions), preds=preds)
    ref = "the reference answers" if preds is None else "the model's own answers"
    title = f"Recovered from the descriptions vs {ref} ({result['clips']} clips, {result['json_failed']} without JSON)"
    name = "faithfulness" if preds is None else "self_consistency"
    _write(args.out, name, result, tables_md(title, result["dimensions"], dims))
    return 0


def add_eval_commands(groups: argparse._SubParsersAction) -> None:
    ev = groups.add_parser("eval", help="score a model's answers (in-domain, other datasets, description faithfulness)")
    cmds = ev.add_subparsers(dest="command", metavar="<command>", required=True)

    c = cmds.add_parser("convert", help="turn 'swift infer' results into a prediction file (joined to the rows by position, checked)")
    c.add_argument("--rows", required=True, metavar="JSONL", help="the rows swift was run on")
    c.add_argument("--swift", required=True, metavar="JSONL", help="swift infer --result_path")
    c.add_argument("--out", required=True, metavar="JSONL")
    c.set_defaults(func=cmd_convert)

    i = cmds.add_parser("indomain", help="score answers to test rows against the rows' reference answers")
    i.add_argument("--dimensions", required=True, metavar="YAML")
    i.add_argument("--rows", required=True, nargs="+", metavar="JSONL", help="test rows (stage 1 and/or stage 2)")
    i.add_argument("--pred", required=True, nargs="+", metavar="JSONL", help="prediction files {id, response}")
    i.add_argument("--out", required=True, metavar="DIR")
    i.set_defaults(func=cmd_indomain)

    o = cmds.add_parser("ood", help="score answers on other datasets against their own ratings")
    o.add_argument("--dimensions", required=True, metavar="YAML")
    o.add_argument("--set", dest="sets", nargs=3, action="append", required=True, metavar=("NAME", "PRED", "TABLE"),
                   help="dataset name, prediction file, reference table CSV (repeatable)")
    o.add_argument("--out", required=True, metavar="DIR")
    o.set_defaults(func=cmd_ood)

    f = cmds.add_parser("faithfulness", help="score labels recovered from descriptions (vs references, or vs --pred)")
    f.add_argument("--dimensions", required=True, metavar="YAML")
    f.add_argument("--rows", required=True, nargs="+", metavar="JSONL", help="stage-1 test rows of the described clips")
    f.add_argument("--extractions", required=True, metavar="JSONL", help="{id: clip id, response: extractor reply}")
    f.add_argument("--pred", nargs="+", metavar="JSONL", help="the model's stage-1 predictions: score self-consistency instead")
    f.add_argument("--out", required=True, metavar="DIR")
    f.set_defaults(func=cmd_faithfulness)
