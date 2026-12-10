# Dataset records: what one clip looks like at every stage

Every stage of the pipeline writes JSON Lines, one object per clip, to
`steps/<step>/records.jsonl` inside the run directory. This page describes the records you will
actually read: what the injector writes, what a labeler writes, the joined **extract record**
(one field per dimension you declared) and the final **dataset record** (the same plus the
description). Read it when you want to analyse a run, feed your own records into a later stage, or
find out why a clip is missing.

## Do it yourself: read a run in ten lines

```python
import json
from collections import defaultdict

by_cell = defaultdict(list)
with open("runs/my_run/steps/extract/records.jsonl", encoding="utf-8") as fh:
    for line in fh:
        rec = json.loads(line)                       # one clip
        by_cell[rec["cell"]].append(rec["overall"])  # a field per dimension, named after the dimension
        for event in rec["events"]:                  # what was injected, with times in seconds
            if event["type"] == "Noise" and event["snr"] < 0:
                print(rec["id"], rec["audio_path"], event["label"], event["start"], event["end"])

for cell, scores in sorted(by_cell.items()):
    print(f"{cell:22s} n={len(scores):6d}  mean overall {sum(scores) / len(scores):.2f}")
```

To get a new field into those records you do not write code either: declare a dimension and run
`extract` again.

```yaml
# dimensions file: three lines say where the value comes from and what it is
- name: snr_estimate
  kind: scalar
  source: my_snr.snr                  # <labeler id>.<field> | manifest.<column> | inject.<event type>
  task_id: Snr
  question: "Estimate the signal-to-noise ratio of this clip in dB."
  params: {range: [-10, 40], decimals: 1, scale: "SNR in dB, higher is cleaner."}
```

```
autosqa datagen label run     --run runs/my_run --only my_snr
autosqa datagen label extract --run runs/my_run --fresh      # the dimensions file changed: the old output is stale
```

## The chain

```
manifests/<CODE>.json ─┐
noise.plan ────────────┴─> inject ──> label.<id> (one per labeler) ──> extract ──> describe.* ──> dataset
                           audio +      scores                        one record     text          extract record
                           events                                     per clip                     + description
```

| Step | Command | Records |
|---|---|---|
| `inject` | `autosqa datagen inject run` | one per input clip, clean clips included: where the audio is, which events were injected |
| `label.<id>` | `autosqa datagen label run` | one per clip: the fields the labeler `provides`, plus `error` |
| `extract` | `autosqa datagen label extract` | one per clip: identity, audio path, a field per stage-1 dimension, the events |
| `dataset` | `autosqa datagen dataset` | the extract record plus the text dimension (`description`); clips without a usable description are absent |
| `data.stage1`, `data.stage2`, `data.replay`, `data.val_small` | `autosqa data build` | training rows ([training_data.md](training_data.md)) |

Every record of every step also carries two bookkeeping keys, `_rid` and `_hash`; they are how
resuming and stale detection work and are never part of the data. Keys starting with `_` are
reserved for them.

## Injector record (`steps/inject/records.jsonl`)

| Field | Meaning |
|---|---|
| `file_id` | the clip's id inside its corpus (from the manifest); the key every later step joins on |
| `clip_id` | the public id, `<prefix>-<corpus code>-<language>-<12 hex>`; a pure function of corpus code and `file_id` |
| `corpus`, `language` | corpus code and language of the corpus file |
| `split` | `train` / `val` / `test`, a stable hash of corpus code and `file_id` |
| `cell` | `clean`, `noise_only`, `distortion_only` or `noise_and_distortion`: what the clip **actually contains** after injection. A clip whose cell draw said `noise_only` but whose noise was dropped (`dropped` below) is recorded as `clean`, so `cell` can differ from what `decide_cells()` drew; `describe.seed` stratifies on this actual value |
| `audio_path` | the **clean** source, exactly as in the manifest (relative to the corpus `audio_root`) |
| `duration` | seconds |
| `meta` | the manifest's extra columns (`speaker`, `gender`, `transcript`, ...) |
| `degraded_path` | the audio to use, `steps/inject/audio/<CODE>/<clip_id>.flac`, relative to the run directory; written for every clip (a clean clip is re-encoded through the same writer) |
| `audio_hash` | hash of the written PCM; regenerating the audio changes it, which invalidates everything computed from the old file |
| `dropped` | normally `[]`; otherwise the reasons planned noise was not applied (`noise:unplaceable`: the placement rejected every attempt; counted and gated by `noise.max_unplaceable`). A clip that draws noise without a plan row is an error of `inject`, never a dropped clip |
| `events` | the injected events, already in their final form (below) |

### Events

```json
{"type": "Noise", "start": 1.25, "end": 4.1, "snr": 3.42, "label": "Rain", "category": "Natural sounds",
 "label_id": "/m/06mb1", "source": "fsd50k", "noise_clip_id": "fsd50k:12345",
 "src_path": "FSD50K/dev_audio/12345.wav", "src_start": 0.0, "src_dur": 2.85}
{"type": "Distortion", "start": 0.8, "end": 3.9, "label": "Clipping", "params": {"percentile_threshold": 22}}
```

| Field | Meaning |
|---|---|
| `type` | `Noise` or `Distortion` (an event dimension selects the events of its `event_type`) |
| `start`, `end` | seconds from the start of the clip, as the injector computed them (the placement picks a start with 3 decimals; a noise event ends on a sample boundary); target and `[Data]` lines round once, when printed |
| `label` | what it is: the canonical label of the noise label space, or the distortion's name. This is the field targets, prompts and evaluation read (`label_field: label`) |
| `snr` | Noise: signal-to-noise ratio in dB, 2 decimals |
| `category`, `label_id`, `source`, `noise_clip_id` | Noise: the label's category and id in the label space, the noise pool source and the pool clip that was used |
| `src_path`, `src_start`, `src_dur` | Noise: the exact slice of the pool file that was mixed in; `src_path` is relative to the `root` of the noise source named in `source` (never absolute), so a pool staged elsewhere leaves the record unchanged |
| `params` | Distortion: the parameters drawn for this clip, nested as the distortion reported them |

Nothing downstream renames or flattens these fields.

## Label record (`steps/label.<id>/records.jsonl`)

`file_id`, one key per provided field, and `error`:

```json
{"file_id": "1089/134686/1089-134686-0000", "mos": 3.4127, "noise": 2.871, "discontinuity": 4.02, "coloration": 3.66, "loudness": 3.9, "error": null}
{"file_id": "1089/134686/1089-134686-0001", "mos": null, "noise": null, "discontinuity": null, "coloration": null, "loudness": null, "error": "NISQA wrote no row for this clip in NISQA_results.csv"}
```

Values are stored as the model produced them (no rounding). A failed clip has every field `null`
and the reason in `error`; such records exist only when you raised that labeler's
`max_error_rate` above its default of 0 ([labelers.md](labelers.md)).

## Extract record (`steps/extract/records.jsonl`)

```json
{"id": "ASQ1k-LS-en-0a1b2c3d4e5f", "file_id": "1089/134686/1089-134686-0000", "corpus": "LS", "language": "en",
 "split": "train", "cell": "noise_only", "audio_path": "steps/inject/audio/LS/ASQ1k-LS-en-0a1b2c3d4e5f.flac", "duration": 10.43,
 "overall": 3.41, "noise": 2.87, "discontinuity": 4.02, "coloration": 3.66, "loudness": 3.9, "naturalness": 3.12,
 "stoi": 0.87, "gender": "F",
 "events": [{"type": "Noise", "start": 1.25, "end": 4.1, "snr": 3.42, "label": "Rain", "...": "..."}]}
```

| Field | Meaning |
|---|---|
| `id` | the injector's `clip_id` |
| `file_id`, `corpus`, `language`, `split`, `cell`, `duration` | copied from the injector record |
| `audio_path` | the **degraded** file (the injector's `degraded_path`), relative to the run directory. The clean source is not part of this record |
| one key per stage-1 scalar / categorical dimension | named after the dimension, resolved through its `source`, stored by its kind: a scalar rounded to `store_decimals` (unrounded when that is `null`), a categorical label checked against `labels` |
| `events` | all injected events of the clip, in injection order, stored **once**: an event dimension has no key of its own, it selects the events whose `type` is its `event_type` from this list. An event dimension with a `label_space` (`{from: distortions}` or `{use: ...}`) has every label checked against it; an unknown label stops `extract` with the clip ids |

The order of the dimension keys is the order of the dimensions file. `file_id` and `id` are both
in the record, so no separate id-mapping file exists. Records come in injector order (corpus order
of `run.yaml`, then manifest order).

### YAML that shapes it

| Key | Where | Meaning | Default |
|---|---|---|---|
| `dimensions` | `run.yaml` | path of the dimensions file (relative to the preset); its stage-1 entries become the record's fields | required |
| `source` | each dimension | `<labeler id>.<field>`, `manifest.<column>` or `inject.<event type in lower case>` | required for stage 1 |
| `params.store_decimals` | scalar dimension | rounding of the stored value; `null` keeps the labeler's float | `null` |
| `params.allow_missing` | categorical dimension | `true`: a clip without a value is kept with `null` | `false` |
| `data.max_missing` | `run.yaml` | largest share of clips that may lack a value of one dimension; those clips are dropped and reported. Above it `extract` stops. A gate: not fingerprinted (raising it makes nothing stale), re-evaluated on every run | `0` |
| `labelers.<id>` | `run.yaml` | must exist for every labeler a `source` names; labelers no dimension reads are not inputs of `extract` | - |
| `qc` | each dimension / `run.yaml` | what `label qc` expects of the values and its thresholds ([labelers.md](labelers.md)) | see there |

The `extract:` section of `run.yaml` takes no keys.

### The report

`steps/extract/extract_report.json` holds the input and output counts, per dimension the number and
share of clips without a value with the reason per clip, the dropped clips with all their reasons,
and the output counts per cell, corpus and split. It is an output of the step: deleting it makes
`autosqa run status` report it and the next `label extract` rewrites it.

## Dataset record

The `dataset` step (`autosqa datagen dataset --run DIR`) joins the extract record with the final
description and adds the text dimension (named `description` in the shipped dimensions file);
nothing else changes. A clip whose description was dropped is absent from `dataset`:

```json
{"id": "...", "file_id": "...", "corpus": "LS", "language": "en", "split": "train", "cell": "noise_only",
 "audio_path": "steps/inject/audio/LS/....flac", "duration": 10.43, "overall": 3.41, "...": "...",
 "events": [...], "description": "The recording is dominated by steady rain between 1.3 s and 4.1 s ..."}
```

The training rows are built from these records by `autosqa data build`
(stage-1 rows from `extract`, stage-2 rows from `dataset`): see [training_data.md](training_data.md).
`autosqa datagen report` computes their statistics and a datasheet ([dataset_report.md](dataset_report.md)).

## Writing records yourself

Each step reads the *contract* of its input, not the program that wrote it. If you already have
degraded audio, you can write `steps/inject/records.jsonl`-shaped records with your own script and
start at `label run`; if you already have scores, write extract-shaped records. Two rules: every
record needs a unique `file_id` (and `id`), and the step directory needs the sidecar the pipeline
writes for its own steps, so produce the records through a small `Step` subclass
([EXTENDING.md](EXTENDING.md)) rather than by copying files into `steps/`.

## Failure modes

| You see | Meaning | What to do |
|---|---|---|
| `input step 'label.x' is not usable: it has not been run ... Run: autosqa datagen label run ...` | a dimension reads labeler `x`, whose step is missing, unfinished or stale | run the printed command |
| `the dimensions cannot be extracted from this run` | a `source` names an unconfigured labeler, a field the labeler does not provide, a kind mismatch, or an `inject.` source that does not match `event_type` | fix the dimensions file or `labelers:`; `autosqa datagen corpus check` shows the same list earlier |
| `record(s) of 'inject' do not follow the injector record contract` | hand-written or outdated injector records; ids and missing fields are listed | regenerate `inject` |
| `record(s) for clips that are not in 'inject'` | the labeler was run on another input step | re-run the labeler on `inject` |
| `missing values above data.max_missing` | per dimension: how many clips have no value, which, and why | fix the labeling, declare `allow_missing: true`, or raise `data.max_missing` to drop them |
| `value(s) were refused by their dimension kind` | a label outside `params.labels`, a score that is not a number | broken data; correct the producer |
| `clip id(s) occur more than once` | two clips share an `id` | two corpora produced the same `file_id` under one code; fix the corpus files |
| `step 'extract' is stale` | the dimensions file (a part that changes a record, see [dimensions.md](dimensions.md), "Which edits recompute what") or an input changed since it ran (the message says which) | `autosqa datagen label extract --fresh` (this also discards the steps computed from it) |
| `is complete but no longer passes its gate(s)` | `data.max_missing` was lowered below the share the complete step measured | raise it back, or fix the labeling and re-run |
