# Evaluation

`autosqa eval` scores a model's answers. Every rule (how an answer is read, which metric a dimension gets) comes
from the dimensions file, the same one that wrote the training targets, so a new dimension is evaluated without new
code.

```
autosqa eval convert      --rows ROWS --swift RESULT --out PRED
autosqa eval indomain     --dimensions DIMS --rows ROWS... --pred PRED... --out DIR
autosqa eval ood          --dimensions DIMS --set NAME PRED TABLE [--set ...] --out DIR
autosqa eval faithfulness --dimensions DIMS --rows ROWS... --extractions FILE [--pred PRED...] --out DIR
```

Each scoring command writes `<DIR>/<command>.json`, with every number unrounded, and `<DIR>/<command>.md`, with the
tables at three decimals. `faithfulness` with `--pred` writes `self_consistency.*` instead.

## Files

**Rows.** The rows are the test files of `autosqa data stage1` / `stage2` (or any chat rows of that layout,
[training_data.md](training_data.md)). Each row id is `<clip id>_<task_id>`; the `task_id` names the dimension, and
the assistant turn is the reference answer.

**Predictions.** A prediction file has one JSON object per answered row:

```json
{"id": "ASQ1k-LS-en-06d9d441c3a7_Overall", "response": "4.2"}
```

`response` must be a string; other keys are ignored. Every row needs exactly one prediction. A missing, repeated or
extra id stops the evaluation and lists the ids.

**From `swift infer`.** `swift infer` writes its results in input order without the row id.
`autosqa eval convert` joins them back to the rows by position. A labelled row must carry the same reference answer
(`labels`) in its result; a target-free row must carry the same audio path. Missing alignment evidence or a mismatch
stops conversion, because a shifted file would score every answer against the wrong reference.

## How answers are read

| kind | answer | metrics |
|---|---|---|
| `scalar` | the first number inside `eval.parse_range` (default `params.range`); none: *unparsed* | PCC, SRCC, MAE over parsed rows; `n`, `parse_rate` |
| `categorical` | the label whose `params.target` text the answer is (case and outer white space ignored); else unparsed | accuracy over all rows (unparsed = wrong); `unparsed` |
| `event` | every line the event parser accepts, of the dimension's `event_type`; none: no event (unparsed unless it is `target.absent`) | presence P / R / F1 over all rows; on true positives, IoU of the first events (`mIoU`) and `typeAcc`; `unparsed` |
| `text` | the stripped text | counted, not scored (see *Descriptions* below) |

Some details of these rules:

- **What counts as a number.** A number is a complete decimal token: `4`, `4.5`, `.5`, `1e-3`. A full stop that ends
  a sentence is not part of it (`It is 4.5.` reads 4.5). A fragment of a malformed token is not read (`4.8.8` has no
  number).
- **Reference answers are read strictly.** A score must be a plain number, a categorical answer a target text, and an
  event answer a parsable line or the absent sentence. Anything else stops the evaluation with the row ids, because it
  means that the rows and the dimensions file do not belong together.
- **Type accuracy compares labels as written.** Case and outer white space are ignored, and no aliases are merged. A
  dataset that writes one of several names of the same class at random therefore scores lower than it would with an
  alias-aware comparison.
- **The event parser.** `eval.parser: auto` (the default) builds the parser from the dimension's own `target.line`, so
  answers are read in exactly the frame the model was trained to write. A placeholder other than `type`, `start`,
  `end` and `label` (such as `{snr}`) must be present but is not scored. To read answers in another format, name a
  parser: `frame`, `pkg.mod:Parser` or `./file.py:Parser`. A parser is any object with
  `parse_line(line) -> (type, start, end, label) | None`; see [EXTENDING.md](EXTENDING.md).
  A parsed event must have finite, non-negative times with `end >= start` and a non-empty string label. A span may
  have zero length (a short sound whose start and end round to the same value); its IoU is then 0. A broken
  reference stops evaluation; a broken prediction is counted as unparsed.
- **Settings with one value so far.** `eval.iou: first_span`, `eval.type_relation: exact` and `eval.collar: null` are
  the only values implemented. Any other value stops the evaluation instead of being ignored.
- **Statistics.** The statistics are plain Python. The order of the rows is the order of the sums.

## Other datasets: `eval ood`

To score a model on another dataset, ask it each dimension's own question about that dataset's clips, convert the
answers, and give the dataset's ratings as a CSV *reference table*. The table has an `id` column (the clip id) and
one column per scalar dimension, named by the dimension's `name`. An empty cell means "no rating":

```csv
id,overall,noise
c01.wav,3.2,4.0
c02.wav,1.8,
```

A prediction for a clip that the table does not list stops the evaluation. A prediction for a dimension that the
dataset does not rate is counted in `no_reference` and left out. List clips without any rating with empty cells. The
table has one row per dataset (`--set NAME PRED TABLE`, repeatable).

## Faithfulness of descriptions: `eval faithfulness`

A text LLM reads each generated description and fills in one JSON object whose keys are the dimension names. The
values follow each kind's `extract_schema`:

- a number for a scalar;
- a label for a categorical dimension;
- `[{start, end, label}]` for an event dimension.

The extraction file has exactly one line per referenced clip:
`{"id": "<clip id>", "response": "<the extractor's reply>"}`. Missing, repeated and extra clip ids stop evaluation.
The first `{` to the last `}` of the reply is read. A present reply without an object counts as an extraction that
states nothing (`json_failed`).

The recovered values are scored with the blocks above. With `--rows` alone the reference is the reference answers
(*faithfulness*); with `--pred` it is the model's own stage-1 answers (*self-consistency*).

Reading rules for extracted values:

- a scalar must be a number inside `parse_range`;
- a categorical value is the label it names or the label whose target text it is;
- an event counts only when it has a usable time (two numbers, end after start). A judgement written in prose is not
  an event.

## Descriptions

A description is not scored by its similarity to the reference description. ROUGE, SBERT and FENSE were tried and
dropped: they measure wording and length more than content. Two sets of references written in different styles (for
example 101- and 135-word paragraphs) give scores that cannot be compared, even for the same model. Descriptions are
evaluated by what they say instead: `eval faithfulness` scores the labels recovered from them.
