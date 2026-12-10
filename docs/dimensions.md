# Dimensions

A *dimension* is one thing the dataset says about a clip: a quality score, the
speaker's gender, the list of injected noise events, the long description.
Each is declared once, in `configs/dimensions/<preset>.yaml`, and that single
declaration drives everything that touches the value: the stage-1 training
row, the `[Data]` block the describer sees, the extraction schema and the
evaluation parameters. Adding a dimension is a YAML edit; Python is needed
only for a new *kind* of value or a new way of printing an event line.

## Add a dimension (YAML only)

Append an entry to the dimensions file. A 1–5 score produced by the labeler
`nisqa` under its field `reverb`:

```yaml
- name: reverb                 # record field that stores the value
  display: Reverberation
  kind: scalar
  source: nisqa.reverb         # <producer>.<field> that supplies it
  task_id: Reverberation       # row id becomes <clip id>_Reverberation
  question: "How would you rate the reverberation? Use the following scale: 5. Dry, 4. Slight, 3. Noticeable, 2. Strong, 1. Very strong."
  params:
    range: [1, 5]
    decimals: 1
    scale: "5: Dry, 4: Slight, 3: Noticeable, 2: Strong, 1: Very strong."
```

Nothing else is required: `autosqa datagen label extract` fills the field and
`autosqa data build` writes one chat row per clip for this dimension
(`question` as the user turn, the value clamped to `range` and printed with
`decimals` places as the assistant turn), in declaration order
([training_data.md](training_data.md)). Then, optionally:

* show it to the describer by adding `{reverb}` to
  `configs/prompts/describe_data.txt` (a dimension the template does not
  mention is not shown);
* if the system prompt contains `{scales}`, the `scale` sentence is listed
  there automatically, labelled with `display`;
* re-pick the few-shot examples if their descriptions should mention it.

A clip without the value is dropped by `extract` and reported; above
`data.max_missing` (default 0) `extract` stops ([dataset_records.md](dataset_records.md)).

## Which edits recompute what

The steps read the dimensions file through *views* (`autosqa/dimensions/views.py`), so an edit makes only the
steps that use the edited part STALE (`autosqa run status` names the file). `extract`, the `describe` steps and
`dataset` read what a value is and what the describer is shown; `data.stage1` reads the stage-1 declarations,
`data.stage2` the stage-2 ones; `data.replay` and `data.val_small` follow the rows they read:

| You edit | STALE |
|---|---|
| a stage-1 `question`, `task_id` or `params.target` (an event dimension's `line`, `formatter` and `absent`, a categorical dimension's target texts) | `data.stage1`, `data.replay`, `data.val_small`: the scores, the descriptions and the dataset are kept |
| the stage-2 `question`, `question_file` (or the text in that file) or `task_id` | `data.stage2`, `data.replay`, `data.val_small` |
| a plug-in file named in the file (`kind: ./my_kinds.py:K`, `target.formatter: ./fmt.py:f`, `label_space.use: ./spaces.py:make`) | the steps that run it: a kind -> `extract` and everything below it; a target formatter -> the `data.*` steps of its stage; a label space -> `extract` and below |
| `eval`, `qc`, a comment | nothing (`eval` is read by the evaluation, `qc` by the `label qc` command) |
| anything else: `source`, `kind`, `stage`, `display`, `probe`, the other `params` (`range`, `store_decimals`, `labels`, `scale`, `describe`, `label_space`, ...), the order of the entries | `extract` and everything below it |

A categorical dimension's `params.absent` is not a target text: the `[Data]` block shows it to the describer
when the value is missing, so editing it recomputes `extract` and everything below it. The leak detector of the
description steps is generated from what the describer is shown (`display`, `scale`, an event `describe.line`,
the scalar sources), never from `params.target`, so a target edit cannot change which descriptions count as
leaks ([descriptions.md](descriptions.md), "Leaks").

## Add a kind or a formatter (Python)

A *kind* is the behaviour behind `kind:`; a *formatter* prints one event line.
Both live in a Python file of your own, say `my_kinds.py`:

```python
from autosqa.core.registry import FORMATTERS, KINDS
from autosqa.dimensions import Kind, MissingValue, is_missing


@KINDS.register("percent")
class PercentKind(Kind):
    name = "percent"
    param_keys = frozenset()                    # params: allows only `scale`

    def store(self, value, spec):               # value as written to the record
        return None if is_missing(value) else float(value)

    def format_target(self, value, spec, *, record=None):   # assistant turn
        if is_missing(value):
            raise MissingValue(spec.name)
        return f"{100 * float(value):.0f}%"

    def describe_value(self, value, spec):      # text of {<name>} in [Data]
        return self.format_target(value, spec)

    def extract_schema(self, spec):             # what the extractor asks for
        return {"type": "number", "minimum": 0, "maximum": 100}


@FORMATTERS.register("integer_snr")
def integer_snr(fields, params):                # one event line, whole-dB SNR
    return f"{fields['type']} ({fields['start']:.1f}s–{fields['end']:.1f}s): {fields['label']}, SNR {fields['snr']:.0f} dB"
```

Point the YAML at the file; nothing has to be installed:

```yaml
- name: confidence
  kind: ./my_kinds.py:PercentKind      # path relative to the working directory
  source: asr.confidence
  task_id: Confidence
  question: "How confident is the transcription?"

- name: noise_event
  kind: event
  ...
  params:
    target: {formatter: ./my_kinds.py:integer_snr, absent: "No noise."}
```

Or load the file once with `autosqa --plugins ./my_kinds.py ...` and use the
bare names (`kind: percent`, `formatter: integer_snr`); `pkg.mod:Symbol` works
for installed packages. `registry.md` describes the three spellings. Names
are resolved once when the YAML is loaded, never per record.

A kind overrides the hooks it needs: `store`, `format_target`,
`describe_value`, `extract_schema`, and optionally `validate(spec)` (call
`super().validate(spec)` first; `param_keys`, `required_params` and
`eval_keys` drive the base checks), `value_of(record, spec)` (default
`record[name]`) and `is_missing`. A formatter is any callable
`(fields, params) -> str`: `fields` are the event's fields (see *Event fields*
below), `params` is the dimension's `target` mapping. Decorate a formatter
that reads `params["line"]` with `autosqa.dimensions.line_formatter` so the
loader insists on `target.line`. Every target formatter must pass the
round-trip check at the end of this page.

## Reference: the YAML keys

The file is a list; its order is the stage-1 task order and the order of the
`{scales}` list. Every error names the file and the dotted path of the
offending key (`dimensions[3].params.range`).

### Keys of every dimension

| Key | Required | Meaning |
|---|---|---|
| `name` | yes | Identifier; the record field the value is stored in. Unique. |
| `kind` | yes | `scalar`, `categorical`, `event`, `text`, or `pkg.mod:Class` / `./file.py:Class`. |
| `task_id` | yes | Suffix of the training-row id, `<clip id>_<task_id>`. Unique, no whitespace. |
| `question` or `question_file` | exactly one | The user turn. `question_file` is a path relative to the YAML file; one trailing newline is stripped. |
| `source` | no | `<producer>.<field>` that produces the value: a labeler (`nisqa.mos`), a manifest column (`manifest.gender`) or the injector (`inject.noise`). `null` for text the describer writes. |
| `stage` | no | `1` (default): one row per clip in the stage-1 data. `2`: the long-description row. |
| `display` | no | Human label; used in the `{scales}` list. Default `name`. |
| `params` | per kind | Kind-specific, validated by the kind (below). Every kind also accepts `scale`, a sentence that feeds `{scales}`. |
| `eval` | no | Evaluation parameters, read by `autosqa eval` ([evaluation.md](evaluation.md)): `extra` for every kind; the scalar kind adds `parse_range`, the event kind `parser`, `iou`, `type_relation`, `collar`. An unknown key is an error at load time; a value the evaluation does not implement is an error when it runs. |
| `qc` | no | What `autosqa datagen label qc` expects of the values: `expect_lower_when` (an event type or a list of them) and the threshold overrides `max_out_of_range`, `flat_sd_frac`, `max_top_value_share`, `max_pinned_share`, `min_gap_frac` (fractions). An unknown key is an error ([labelers.md](labelers.md), "Checking the labels"). |
| `probe` | no | A regular expression (case-insensitive) that says whether a free-text description talks about this dimension; `describe fewshot` ranks seed descriptions by the share of probed dimensions they cover ([descriptions.md](descriptions.md)). |

### `scalar`: a number on a fixed range

```yaml
params:
  range: [1, 5]                 # required; the target is the value clamped to it
  decimals: 1                   # required; target precision
  scale: "5: Excellent, 4: Good, 3: Fair, 2: Poor, 1: Bad."   # required
  direction: higher_is_better   # or lower_is_better (default higher_is_better)
  store_decimals: 2             # rounding of the stored value; null (default) keeps it as produced
eval:
  parse_range: [0.5, 5.5]       # evaluation: the first number of an answer inside this interval (default: range)
```

Target: `3.74 -> "3.7"`; `0.934 -> "0.93"` with `decimals: 2`. `[Data]` text:
`str` of the stored value (`3.72`). A non-numeric value is a broken record
(`ContractError`), not a missing one.

### `categorical`: one label out of a closed list

```yaml
params:
  labels: [M, F]                                  # required
  target: {M: "Male voice.", F: "Female voice."}  # required; exactly one entry per label
  allow_missing: false          # true: a missing value writes `absent` instead of failing
  absent: "Unspecified voice."  # required when allow_missing is true
  describe: {F: female}         # [Data] text per label; default the label itself
  describe_absent: "unknown"    # [Data] text when missing and allowed; default `absent`
```

A value outside `labels` is a `ContractError`.

### `event`: time-stamped events of one type

```yaml
params:
  event_type: Noise             # required; the `type` of the events this dimension owns, and {type}
  label_field: label            # required; the event field exposed as {label} (the injector writes `label`)
  target:
    formatter: template         # default template; or pkg.mod:fn / ./file.py:fn
    line: "{type} ({start:.1f}s–{end:.1f}s): {label}, SNR {snr:.1f} dB"   # required by `template`
    absent: "There is no noticeable noise in this audio clip."           # required
  describe:
    line: "  - [{start:.1f}, {end:.1f}] {type}: {label} at SNR {snr} dB"  # required
    absent: ""                  # text of {noise_event} when the clip has no event; default empty
  label_space: {from: distortions}   # optional; see below
eval: {parser: auto, iou: first_span, type_relation: exact, collar: null}
```

Target: one `target.line` per event, joined with newlines, or `target.absent`.
`{events}` in the `[Data]` block: one `describe.line` per event of the record
**in record order**, each rendered by the dimension whose `event_type` matches,
or `  (none - clean speech, no injected events)` when there is none.

A record keeps its events once, in the shared `events` list; each event
dimension picks the ones whose `type` equals its `event_type` (a hand-built
record may still carry them per dimension under the dimension's `name`, which
is then preferred).

`label_space` declares the closed set of labels the evaluation scores against, and `label extract` refuses
an event whose label is outside it (the clip ids are listed):
`{from: distortions}` (the distortion types of the run) or `{use: <factory>,
...}`, the same declaration the noise plan takes: `{use: flat, table:
labels.csv}` (a CSV with a `label` column and optional `category` and
`aliases` columns, aliases separated by `|`), `{use: audioset_leaves, table:
...}` (the labelled AudioSet nodes, as in the shipped preset) or your own factory (`use: ./my_spaces.py:factory`; a relative file path in a
dimensions file is taken from the directory you run `autosqa` from, so prefer an
absolute path or `${VAR}` here). The loader only checks the shape: `use` must resolve
in `LABEL_SPACES` and every key the factory lists in `file_keys` must be
present (a path, or `null` where the factory allows it). Table paths are
written relative to the YAML file. See [noise_pool.md](noise_pool.md),
"A label space", for writing one.

### `text`: free text

No `params`. Target: the stripped text; empty text is missing. A text
dimension cannot appear in the `[Data]` block.

## Event fields and line templates

An event is a dict: a `type`, a time span and whatever the injector recorded.
The span is either numeric `start` / `end` seconds or the string
`time: "[start, end]"`. Before a line is rendered the event is flattened into
its *fields*: every key of the event, plus `start` and `end` as floats, `type`
set to the dimension's `event_type` and `label` set to the value of
`label_field`. Noise events in the shipped preset also carry `snr`.

`target.line` and `describe.line` are plain `str.format` templates over those
fields:

* every placeholder must have a value; a missing one (`None`, empty string,
  NaN, or absent from the event) raises `MissingValue`. A dimension whose
  events never carry a field leaves it out of its template: the distortion
  line has no SNR part;
* placeholders are plain field names, optionally with a conversion or format
  spec (`{snr:.1f}`, `{label!r}`); attribute access, indexing and
  auto-numbering are rejected when the YAML is loaded;
* literal braces are written `{{` and `}}`; every other character, square
  brackets included, is literal (`[{start:.1f}, {end:.1f}]` prints
  `[9.5, 14.5]`);
* a value that cannot be printed with its format spec (a string where `:.1f`
  expects a number) is a `ContractError`.

The `[Data]` template (`describe_data.txt`) is rendered the same way over the
dimension names and `{events}`; a placeholder that names no dimension is a
`ConfigError`, and placeholders there carry no format spec (values are
already text).

## The round-trip rule

Predictions are scored by parsing the model's lines back into events, so a
target line must keep the frame the parser recognises:

```
<Type> (<start>s–<end>s): <label>
<Type> (<start>s–<end>s): <label>, SNR <x> dB
```

Note the en dash between the two times. Anything after the label other than
`, SNR ... dB` is read as part of the label.

When the YAML is loaded, each event dimension's target line is rendered for a
synthetic event (`type` = `event_type`, `start` 1.2, `end` 3.4, `label`
`"Xyz"`, `snr` 5.0) and parsed back with the `frame` parser
(`EVENT_PARSERS["frame"]`); the declaration is rejected unless
`(<event_type>, 1.2, 3.4, "Xyz")` comes back. So a target line may only use
the placeholders `type`, `start`, `end`, `label` and `snr`, and a custom
formatter must print the same frame. `describe.line` is free-form: only the
target line is parsed.

## Missing values

`None`, an empty string and NaN are missing; zero, `false` and an empty list
are values. `extract` drops a clip that lacks a value of a dimension, counts
it per dimension and stops above `data.max_missing`; `dataset` drops a clip
without a description (gated by `describe.collect.max_dropped`). A kind
raises `MissingValue` where it needs a value it does not have: by the time
`autosqa data build` writes the rows nothing can be missing any more, so a
`MissingValue` there is a broken record and stops the build with the clip ids.
A value of the wrong shape (a non-numeric score, a label outside the list, an
event without a span) is a `ContractError` and always stops the build. A
categorical dimension opts into a written fallback with `allow_missing: true`
and `absent`.
