# Training data: chat rows for ms-swift

The dataset records say what each clip is (scores, gender, events, a description). Training needs
*questions and answers*: one chat row per thing to learn, with the audio attached. `autosqa data build`
turns the records into those rows, and `autosqa data export` writes them with absolute audio paths in the
layout the training recipe reads. The questions and the answer formats come from the dimensions file, so a
new dimension gets its training rows without code ([dimensions.md](dimensions.md)).

## Do it yourself

```bash
# after `autosqa datagen label extract` (stage-1 rows) and `autosqa datagen dataset` (stage-2 rows):
autosqa data build  --run runs/my_run          # data.stage1, data.stage2, data.replay, data.val_small
autosqa data export --run runs/my_run          # -> runs/my_run/export/, absolute audio paths
head -c 600 runs/my_run/export/stage1/train.jsonl
```

```yaml
# run.yaml (the preset sets these; no package defaults: a sample size belongs to the dataset)
data:
  val_small: {stage1: 3000, stage2: 1500, seed: 42}   # rows for the evaluation during training
  replay: {hours_per_task: 20, seed: 42}              # stage-1 rows mixed into stage-2 training
  max_missing: 0                                      # a gate of `extract` (dataset_records.md)
```

A run without descriptions (a stage-1-only experiment, or a dimensions file without a stage-2 entry) still
builds its stage-1 rows: `data.stage1` reads `extract`, not `dataset`. `autosqa data build` then builds
`data.stage1` and `data.val_small` (set `val_small.stage2: null`) and says so.

## What a row looks like

One JSON object per line, written with `json.dumps(row, ensure_ascii=False)`:

```json
{"messages": [{"role": "user", "content": [{"type": "audio", "audio": "/abs/runs/my_run/steps/inject/audio/LS/ASQ1k-LS-en-0a1b2c3d4e5f.flac"},
                                          {"type": "text", "text": "How would you rate the overall quality of the audio? Use the following scale: 5. Excellent, 4. Good, 3. Fair, 2. Poor, 1. Bad."}]},
              {"role": "assistant", "content": [{"type": "text", "text": "3.7"}]}],
 "id": "ASQ1k-LS-en-0a1b2c3d4e5f_Overall"}
```

| Part | Comes from |
|---|---|
| `id` | `<clip id>_<task_id>`; `task_id` of the dimension |
| user text | the dimension's `question`, or the text of its `question_file` (one trailing newline removed) |
| assistant text | the dimension kind's target: a scalar clamped to `range` and printed with `decimals` places (`3.7`, `0.87`); a categorical label's `target` text (`Female voice.`); one line per event (`Noise (1.2s–4.1s): Rain, SNR 3.4 dB`) or the `absent` sentence; the description, stripped |
| audio | the record's `audio_path` (the degraded file); absolute after `data export` |

Stage-1 has one row per (clip, stage-1 dimension), the dimensions in the order of the dimensions file; stage 2
has one row per clip (the text dimension). Within a file, rows follow the record order.

## The steps and their files

| Step | Reads | Writes (`steps/<step>/`) | What |
|---|---|---|---|
| `data.stage1` | `extract` | `train.jsonl`, `val.jsonl`, `test.jsonl` | one row per (clip, stage-1 dimension); the clip's `split` picks the file |
| `data.stage2` | `dataset` | `train.jsonl`, `val.jsonl`, `test.jsonl` | one row per clip for the description |
| `data.replay` | the two above | `train.jsonl`, `replay_report.json` | the stage-2 training mix (below) |
| `data.val_small` | the two above | `stage1.jsonl`, `stage2.jsonl` | small fixed val subsets (below) |

Inside `steps/` the audio paths are **relative to the run directory**: nothing machine-specific is stored, so
a copied or moved run stays up to date. That is why training reads the export, not these files.

**Why stage 1 reads `extract`.** A stage-1 row needs no description. Reading `extract` lets you train
stage 1 before the descriptions exist, and a clip whose description was dropped (only possible after raising
`describe.collect.max_dropped`) keeps its stage-1 rows. With the default `max_dropped: 0` both steps hold the
same clips.

### The replay mix (`data.replay`)

Stage 2 starts from the stage-1 model; trained on descriptions alone it forgets how to score. The stage-2
training file therefore mixes in stage-1 train rows, measured in hours of audio per stage-1 task:

1. for task number `i` (dimension order), the train clips are shuffled with `random.Random(seed + i)` and rows
   of that task are taken in that order until their durations reach `hours_per_task` hours (the row that
   crosses the budget is included);
2. the stage-2 train rows, followed by the replay rows of task 0, 1, ..., are shuffled together with
   `random.Random(seed)`.

Durations are the records' `duration`. `replay_report.json` lists rows and hours per task and the replay share
(10 tasks x 20 h next to about 1,000 h of descriptions: about 18 % of the rows). A task whose train split holds
fewer hours than `hours_per_task` is an error.

### The val subsets (`data.val_small`)

The training recipe evaluates on a few thousand rows rather than on the whole val split. For each subset the
rows of `val.jsonl` are shuffled with `random.Random(seed)` and the first `val_small.<subset>` rows are kept:
`stage1.jsonl` from `data.stage1`, `stage2.jsonl` from `data.stage2`. Rows are drawn, not clips. Asking for
more rows than val holds is an error.

## Exporting for training

```bash
autosqa data export --run runs/my_run                                  # -> runs/my_run/export/
autosqa data export --run runs/my_run --out /data/train --audio-root /local_ssd/my_run
```

The export writes exactly these files (the `stage2*` ones only when a stage-2 dimension is declared):

```
<out>/stage1/{train,val,test}.jsonl      <out>/stage1/val_small.jsonl
<out>/stage2/{train,val,test}.jsonl
<out>/stage2_replay/train.jsonl          <out>/stage2_replay/val_small.jsonl
<out>/export.json                        run, audio root, per file: source step, checksums, rows
```

They are written into a new temporary directory next to `<out>`, which then replaces `<out>` as a whole: no
file of an earlier export survives, and an interrupted export leaves the previous one as it was. An existing
`<out>` that is not empty and has no `export.json` is not an earlier export; it is refused and nothing in it is
deleted.

Each audio path becomes `os.path.abspath(<audio root>/<audio_path>)`. The audio root is the run directory,
or with `--audio-root` a directory that stands in for it, for example a copy of the run's `steps/inject/audio`
tree on a faster disk (keep the `steps/inject/audio/...` part below it). The export refuses to write
anything when one of the steps it exports (`data.stage1`, `data.val_small`, and with a stage-2 dimension
`data.stage2`, `data.replay`) is not built, unfinished or STALE -- the message names each step and the command to
run -- or when an audio file does not exist under the audio root. After moving the run, export again: the old
export points at the old place.

The rows steps themselves check the audio inside the run directory (`steps/inject/audio`, where `inject` writes
it), so build the rows where the run's audio is; only the export reads a staged copy through `--audio-root`.

## Training with the rows

The [training examples](../examples/train/README.md) use ms-swift to apply LoRA to the audio language model in
two stages. They read the exported files this way:

* stage 1 trains on `stage1/train.jsonl` and evaluates on `stage1/val_small.jsonl`;
* stage 2 continues from the stage-1 adapter, trains on `stage2_replay/train.jsonl` and evaluates on
  `stage2_replay/val_small.jsonl`;
* `stage1/test.jsonl` and `stage2/test.jsonl` are the held-out test sets.

The rows carry no system message. No `--system` is passed to ms-swift, so ms-swift's chat-template default
system prompt applies. The hyper-parameters are in the recipe, not here.

## YAML reference

| Key | Read by | Meaning | Default |
|---|---|---|---|
| `data.val_small.stage1` | `data.val_small` | rows drawn from the stage-1 val rows | required |
| `data.val_small.stage2` | `data.val_small` | rows drawn from the stage-2 val rows; `null` exactly when no stage-2 dimension is declared | required |
| `data.val_small.seed` | `data.val_small` | seed of the shuffle | required |
| `data.replay.hours_per_task` | `data.replay` | hours of stage-1 train rows per stage-1 task (positive) | required |
| `data.replay.seed` | `data.replay` | `seed + task index` per task, `seed` for the final shuffle | required |
| `data.max_missing` | `extract` | a gate, see [dataset_records.md](dataset_records.md) | `0` |
| `question` / `question_file`, `task_id`, `params.target` | the `data.*` steps | in the dimensions file ([dimensions.md](dimensions.md)) | - |

Any other key under `data:` is an error. `data.stage1` and `data.stage2` take no keys.

## Command line

```
autosqa data build     --run DIR [--fresh]     # the four steps below, in order
autosqa data stage1    --run DIR [--fresh]
autosqa data stage2    --run DIR [--fresh]
autosqa data replay    --run DIR [--fresh]
autosqa data val-small --run DIR [--fresh]
autosqa data export    --run DIR [--out DIR] [--audio-root DIR]
```

Each step prints a summary block (clips, hours and rows per split; rows and hours per replay task; subset
sizes). `--fresh` discards a STALE step and every step computed from it.

## Records

`steps/data.stage1/records.jsonl` and `steps/data.stage2/records.jsonl`, one per clip:

```json
{"id": "ASQ1k-LS-en-0a1b2c3d4e5f", "split": "train", "audio_path": "steps/inject/audio/LS/ASQ1k-LS-en-0a1b2c3d4e5f.flac",
 "duration": 14.2, "targets": {"Overall": "3.7", "Noise": "3.3", "...": "..."}}
```

`steps/data.replay/records.jsonl`: one per stage-1 task, `{task_id, index, rows: [row ids in draw order], n_rows,
hours}`. `steps/data.val_small/records.jsonl`: one per subset, `{subset, source_step, size, n_source, ids}`.

## What recomputes when

| You edit | STALE |
|---|---|
| a stage-1 question, `task_id` or target template (`params.target`) in the dimensions file, or a target formatter plug-in it names | `data.stage1`, `data.replay`, `data.val_small` (nothing above them; the stage-2 rows are kept) |
| the stage-2 question, `question_file` (or its text) or `task_id` | `data.stage2`, `data.replay`, `data.val_small` |
| `data.replay.*` | `data.replay` |
| `data.val_small.*` | `data.val_small` |
| anything that changes a record (labels, injection, descriptions) | the step that produces it and everything below, `data.*` included |

## Failure modes

| You see | Meaning | What to do |
|---|---|---|
| `split that is not one of ['train', 'val', 'test']` | a record with another split value (hand-written records) | fix the producer of the records |
| `have no audio file in the run directory` | the degraded audio of the listed clips is gone (deleted, not staged back) | restore `steps/inject/audio` (or re-run `inject`) |
| `dimension 'x': N clip(s) yield no target` | a record without a value reached the rows; `extract` and `dataset` never let one through | the records were written by hand, or the dimensions file changed without re-running `extract` |
| `row id(s) occur more than once` | a clip id ends in `_<task_id>` of another clip | rename the `task_id` |
| `the train split holds X h ... less than the Y h requested` | `hours_per_task` is larger than the train split | lower `data.replay.hours_per_task` |
| `asks for N rows, but ... has only M val rows` | `val_small` is larger than val | lower `data.val_small.<subset>` |
| `set it to null` (`data.val_small.stage2`) | no stage-2 dimension is declared, so there is no stage-2 subset | write `stage2: null` |
| `input step 'extract' is not usable ... Run: ...` | the input is missing, unfinished or STALE | run the printed command |
| `step 'data.stage1' is stale` | the dimensions file or the input changed (the message says which) | `autosqa data build --run DIR --fresh` |
| `data export`: `do not exist under the audio root` | the audio root does not hold the audio (staging incomplete, wrong `--audio-root`) | stage the audio or fix the path; nothing was written |
| `data export`: `data.replay: not built` (or `its status is ...`, `STALE: ...`) | a step the export needs was never built, was discarded by a `--fresh` run, is unfinished or STALE | run the printed command (`autosqa data build --run DIR`, with `--fresh` for a STALE step); nothing was written |
| `data export`: `is not an earlier export` | `--out` names a non-empty directory without `export.json`; the export would replace it as a whole | give a new or empty `--out` |
