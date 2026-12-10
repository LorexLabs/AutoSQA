# Labelers: expert models that score every clip

A *labeler* is an expert model (a MOS predictor, an intelligibility measure, a classifier) that
looks at each clip and writes a few fields per clip. Every labeler you list in `run.yaml` runs as
its own resumable step and writes its own file, `steps/label.<id>/records.jsonl`; the `extract`
step then joins those files by `file_id` into one record per clip, and `label qc` checks that the
scores look like they belong to the audio. You never edit pipeline code to add one.

```
autosqa datagen label run     --run runs/x     # the labelers the dimensions read -> steps/label.<id>/ (--all: every entry)
autosqa datagen label extract --run runs/x     # join -> steps/extract/records.jsonl (one record per clip)
autosqa datagen label qc      --run runs/x     # gates -> reports/label_qc.json, exit status 1 on failure
```

## Add your own expert model in fifteen lines

Put a class in any Python file, say `my_labelers.py` next to your preset:

```python
from autosqa.core.audio import load_pair
from autosqa.datagen.labeling import PerClipLabeler

class Pesq(PerClipLabeler):
    name = "pesq"                                       # default instance id
    requires = frozenset({"audio:degraded", "audio:clean"})   # what every clip must have
    provides = {"pesq": "scalar"}                       # output field -> dimension kind
    config_keys = frozenset({"mode"})                   # parameters you accept from YAML

    def worker_setup(self):                             # once per worker process
        from pesq import pesq                           # any library you like: imported here, not at the top
        self._pesq = pesq

    def label_one(self, clip):                          # one clip; runs in a process pool
        clean, degraded, sr = load_pair(clip, sr=16000)
        return {"pesq": float(self._pesq(sr, clean, degraded, self.params["mode"]))}
```

(The same file ships as [`examples/labelers/pesq_labeler.py`](../examples/labelers/pesq_labeler.py).)
Reference it from your preset by file path (relative to the preset, or absolute;
the three spellings are in [EXTENDING.md](EXTENDING.md)) and give it its parameters:

```yaml
labelers:
  pesq: {use: ./my_labelers.py:Pesq, mode: wb, workers: 16}
```

Declare the dimension that reads it (`source: <labeler id>.<field>`) in your dimensions file:

```yaml
- name: pesq
  kind: scalar
  source: pesq.pesq
  task_id: Pesq
  question: "Predict the PESQ score of this audio (1.0 to 4.5)."
  params: {range: [1.0, 4.5], decimals: 2, scale: "1.0 (bad) to 4.5 (excellent)"}
```

Then run it:

```
autosqa datagen label run --run runs/my_run --only pesq
```

That is all. The framework loads the input records, checks that every clip has the audio your
`requires` asks for (and stops with the list of offending ids if not), calls `label_one` for each
clip in `workers` processes, checkpoints as it goes, resumes if the job is killed, refuses to reuse
old results when the configuration, the upstream data or the plug-in file itself changed (a labeler
given as `./file.py:Class` is fingerprinted, so fixing `label_one` and running again recomputes instead of
saying "up to date"; `autosqa run status` shows the step as STALE; `--fresh` recomputes), and prints a
summary block when it finishes:

```
== label.pesq ==
  labeler      pesq (autosqa_plugin_my_labelers_....Pesq)
  on           degraded (input step 'inject', field 'degraded_path')
  provides     pesq:scalar
  records in   147900
  records out  147900
  scored       147900
  failed       0 (0.00%); max_error_rate in force 0.00% -> ok
```

### Which base class

| Base class | Implement | Use when |
|---|---|---|
| `PerClipLabeler` | `label_one(clip) -> {field: value}` | one clip at a time; CPU work parallelised over `workers` processes (STOI, PESQ). Load a model in `worker_setup()`; it runs once per worker. |
| `BulkLabeler` | `label_all(clips) -> {file_id: {field: value}}` | the model wants a whole batch or a file list (a subprocess tool, an ONNX session). |
| `Labeler` | `label(clips)` yielding `(file_id, fields)` | you control batching yourself (DistillMOS does, because its scores depend on the batch). |

`clip` is a `ClipRef`: `clip.file_id`, `clip.degraded` (path of the audio to label), `clip.clean`
(path of the clean reference, or `None`), `clip.meta` (the whole input record with the manifest
columns at the top level: `clip.meta["transcript"]` works on the injector output, where manifest
columns travel under `meta`, and on a scanned clean corpus alike). On the injector output the clean
reference is the record's `audio_path` under the `audio_root` of the corpus named by the record's
`corpus` field. `autosqa.core.audio` gives you `load_audio(path, sr=..., mono=True)`
(mono = channel mean, resampled with soxr when `sr` differs) and `load_pair(clip, sr=...)`
(both files, equal rates enforced, truncated to the shorter one).

Models that need optional packages (torch, onnxruntime) must import them inside `worker_setup()` /
`setup()`, not at the top of the file, so that `autosqa datagen label list` works everywhere.

### Marking a clip as failed

Return `self.failure("reason")` (or raise `ClipFailure("reason")`; an `AudioError` from a corrupt
file counts as one too). The record is written with every provided field `None` and
`error: "reason"`. Any other exception aborts the run: only what you declare a per-clip failure is
ever skipped, and skipped clips are counted, printed and gated (see `max_error_rate`).

## YAML reference

`labelers:` is a **mapping keyed by instance id**. The id names the step directory
(`steps/label.<id>`) and is what a dimension's `source:` and a corpus's `filtering.labelers:`
refer to. Two entries may use the same class with different parameters.

```yaml
labelers:
  distillmos: {use: distillmos}                                  # per_clip batching (default)
  dnsmos:     {use: dnsmos, chunk: 512}
  emotion:    {use: hf_audio_classifier, model: superb/hubert-large-superb-er, revision: <commit>,
               label_map: {neu: neutral, hap: happy, ang: angry, sad: sad}}   # every label of the model
  pesq:       {use: ./my_labelers.py:Pesq, mode: wb, workers: 16, max_error_rate: 0.001}
```

| Key | Meaning | Default |
|---|---|---|
| `use` | which labeler: a built-in name (`autosqa datagen label list`), `pkg.module:Class`, or `./file.py:Class` | the entry's id |
| `max_error_rate` | fraction of clips that may fail before the step aborts; `0` means any failure aborts, at the first failing batch | `0` |
| `workers` | processes for a `PerClipLabeler` (`1` = in-process). Workers are spawned and rebuild the labeler from `run.yaml` (the class is re-imported, a `./file.py:Class` plug-in by path), so a labeler written next to the preset works with any number of workers; a class defined inside a function does not | `1` |
| `chunksize` | clips handed to a worker at a time | `8` |
| any other key | a parameter of the labeler; must be in its `config_keys`, otherwise the run refuses to start (typos never pass) | labeler-specific |

Editing an entry makes that step (and everything downstream of it) STALE -- except `max_error_rate`, which is a
*gate*: it never changes a score, so it is not fingerprinted. Raise it in `run.yaml` to accept failures after the
fact (the step stays up to date and completes on the next run), or pass `--max-error-rate` on the command line
for one run only. The gate is re-evaluated on every run: lower it below what a complete step measured and the
next `label run` (and `autosqa run verify`) fails with a `GateError` (see [EXTENDING.md](EXTENDING.md)).

What a labeler declares in code (read with `autosqa datagen label list`):

| Attribute | Meaning |
|---|---|
| `requires` | subset of `audio:degraded` (the audio to label), `audio:clean` (a clean reference), `manifest:<column>` (a record field). Checked on every input record before any model loads. |
| `provides` | `{field: kind}`; `kind` is a dimension kind (`scalar`, `categorical`, `event`, `text`, or a plugin kind). `autosqa datagen label run` checks the run's dimensions against it before starting. A labeler whose fields depend on its configuration overrides the classmethod `provides_for(params)` instead (next section). |
| `config_keys` | the parameter names accepted under its entry. |

### Fields chosen by the configuration: `provides_for`

Some labelers are one class used with different field lists: a statistic chosen in the YAML, a table of
scores you already have (one instance per table, each with its own columns). Such a class does not set
`provides`; it overrides the classmethod `provides_for(params)`, which receives the `labelers.<id>` entry
without the base keys and returns `{field: kind}`:

```python
class LevelStats(PerClipLabeler):
    name = "level_stats"
    config_keys = frozenset({"stats"})

    @classmethod
    def provides_for(cls, params):            # called with labelers.<id>; must not load anything
        if not params.get("stats"):
            raise ConfigError("'stats' must be a non-empty list")   # reported at labelers.<id>
        return {s: "scalar" for s in params["stats"]}

    def label_one(self, clip):
        wav, _ = load_audio(clip.degraded)
        return {s: STATS[s](wav) for s in self.provides}           # self.provides: this instance's fields
```

```yaml
labelers:
  level: {use: ./level_stats.py:LevelStats, stats: [rms_dbfs, peak_dbfs]}
```

Every instance carries its own `self.provides`, which the framework uses to validate each result, to write
the output records and in the summary; the preflight of `label run` and `corpus check` calls
`provides_for` with each entry's parameters (without constructing the labeler) and checks the dimensions
against the result. The complete file is
[`examples/labelers/level_stats.py`](../examples/labelers/level_stats.py). A labeler that reads no audio
at all (scores computed elsewhere, joined from a table by `clip.file_id`) declares `requires = frozenset()`;
it then runs on a corpus whose audio has not been downloaded yet (see "A corpus you know from a table" in
[corpus_and_filtering.md](corpus_and_filtering.md)). Declare such a table in `external_files()` so that
editing it makes the step STALE.

### The `error` field and `max_error_rate`

Every output record carries `error` (`None` when the clip was scored). A failed clip has
`error: "<reason>"` and `None` in every provided field. The step summary lists the failed ids and
the threshold in force; when the failure rate is above it the step ends with an error naming the
ids and is never marked complete, so nothing downstream can consume a partially failed labeling
by accident. Raise the threshold in the preset only when you have looked at the reasons.

### DistillMOS batching

DistillMOS pads every clip of a batch to the longest one before scoring, so a clip's score depends
on the clips it was batched with. `batching:` chooses:

| Mode | Behaviour | Keys |
|---|---|---|
| `per_clip` (default) | each clip alone; the score is a function of the clip only | `chunk` (records per checkpoint, 64) |
| `fixed_batch_zero_pad` | consecutive batches of `batch_size` records in input order, zero-padded to the longest | `batch_size` |
| `sample_budget` | within each `chunk`, sort by length and grow batches while `(n+1) * longest <= max_batch_samples` and `n < max_count`; the fastest mode | `chunk`, `max_batch_samples`, `max_count` |

The AutoSQA-1k clean-corpus scores were made with `sample_budget` and the values in the shipped preset; a
batched mode reproduces scores only for the same set and order of clips. A new dataset whose scores should
depend on each clip alone uses `per_clip`.

## Scoring the clean corpus (filtering)

The same labelers score clean clips before selection: a corpus file lists the ids it wants under
`filtering.labelers`, and the labeler is run *on* that corpus:

```yaml
# configs/corpora/LS.yaml
filtering:
  labelers: [distillmos, dnsmos]
  rules:
    - {rule: gate, field: distillmos, threshold: 4.0, op: ">"}
    - {rule: top_hours, hours: 500, rank_by: dnsmos_ovrl}
```

```
autosqa datagen corpus scan   --run runs/x               # steps/corpus.scan@LS
autosqa datagen label run     --run runs/x --on clean    # steps/label.distillmos@LS, steps/label.dnsmos@LS
autosqa datagen filter select --run runs/x               # joins them, applies the rules, writes manifests/LS.json
```

`--on clean` runs, for every corpus with a `filtering` block (or `--corpus CODE`), the labelers
that block names (or `--only ID`), reading `corpus.scan@<CODE>` and resolving `audio_path`
against the corpus `audio_root`. The step is named `label.<id>@<CODE>`, its configuration is the
same `labelers.<id>` entry, and `clip.degraded` is the clean file (`clip.clean` too). A labeler
that compares degraded with clean audio (`requires` both) cannot run on a clean corpus and says so.
The rule fields (`distillmos`, `dnsmos_ovrl`) are the labelers' provided field names; the `error`
bookkeeping field is not joined. A clip whose `error` is set (only possible when you raised that
labeler's `max_error_rate` above 0) is dropped by `filter select` before the rules run, with
`dropped_by: unscored`; the ids and reasons are printed and written to `selection_report.json`.

## From labels to records: `extract`

`autosqa datagen label extract --run DIR [--fresh]` runs the step `extract`: for every clip of
`steps/inject` it resolves each stage-1 dimension of your dimensions file through its `source` and
writes one record (`steps/extract/records.jsonl`, described field by field in
[dataset_records.md](dataset_records.md)).

| `source` | where the value comes from |
|---|---|
| `<labeler id>.<field>` | that field of the clip's record in `steps/label.<labeler id>` |
| `manifest.<column>` | the manifest column, which the injector carries along under `meta` |
| `inject.<event type>` | the clip's injected events of the dimension's `event_type` (`inject.noise` for `event_type: Noise`, `inject.packet_loss` for `Packet Loss`) |

Only the labelers that some dimension reads are inputs of `extract`. A labeler you run to audit the
audio (DistillMOS, DNSMOS in the shipped preset) is not, so re-running it never makes `extract`
STALE; re-running a labeler that a dimension reads does, and `extract` then refuses to reuse its
output until you pass `--fresh`.

**Missing values.** A clip has no value for a dimension when the labeler failed on it (`error` is
set), wrote `null`, has no record for it, or when the manifest column is absent or empty. These are
counted per dimension, with the ids and the reason. A dimension that declares `allow_missing: true`
keeps the clip with a `null` value. For every other dimension the share of clips without a value is
gated by `data.max_missing` (a fraction; default `0`): above it the step stops and lists the ids;
within it the clips are dropped from the output, printed in the summary and listed in
`steps/extract/extract_report.json`.

**Preflight.** `autosqa datagen corpus check --run DIR` verifies, before any audio is touched, that
every `<labeler>.<field>` source names a configured labeler that provides that field with the
dimension's kind, that a classifier's `label_map` only produces labels of the dimension, that every
`manifest:<column>` a labeler requires is filled in the manifests, and that an `inject.<type>`
source names the dimension's event type. `label run` and `label extract` repeat the checks they
depend on.

## Checking the labels: `label qc`

A labeling job can end "successfully" with scores that belong to other audio (a stale cache, a wrong
path): nothing is null, everything parses, and the dataset is wrong. `autosqa datagen label qc --run
DIR` reads `steps/extract` (which must be complete and not stale), prints one row per dimension,
writes `reports/label_qc.json` and exits with status 1 when a gate fails.

| Gate | Fails when | Threshold (`qc:` in `run.yaml`) | Default |
|---|---|---|---|
| `too_few` | a scalar dimension has fewer numeric values | `min_values` | `100` |
| `out_of_range` | the share of values outside `params.range` is larger | `max_out_of_range` | `0` |
| `flat` | the standard deviation is below this fraction of the range width | `flat_sd_frac` | `0.0375` (0.15 on a 1-5 scale) |
| `spiked` | the most frequent value, rounded to `top_value_decimals` (`2`), holds a larger share | `max_top_value_share` | `0.30` |
| `pinned` | a larger share of the values sits at or beyond an end of the range | `max_pinned_share` | `0.30` |
| `not_lower` | the dimension declares `qc: {expect_lower_when: ...}` and mean(clips without such an event) minus mean(clips with one) does not exceed this fraction of the range width; an empty group fails too | `min_gap_frac` | `0` (strictly lower) |
| `unknown_labels` | a categorical value is not one of `params.labels` | - | - |

`expect_lower_when` is the one thing the check cannot guess, so the dimension says it:

```yaml
- name: noise
  kind: scalar
  source: nisqa.noise
  qc: {expect_lower_when: Noise}                 # or [Noise, Distortion]; clips WITH such an event must score lower
- name: stoi
  qc: {expect_lower_when: Noise, max_pinned_share: 0.5}   # a dimension may override the fraction thresholds for itself
```

In the shipped dimensions `overall`, `noise` and `stoi` expect to be lower when a `Noise` event is
present. `expect_lower_when` is literal (the mean must be *lower*); it applies to scalar dimensions
only. Event dimensions are reported (clips with an event, events, distinct labels) without gates.
A small toy run will fail `too_few`: lower `qc.min_values` for it.

## Command line

```
autosqa datagen label run     --run DIR [--on degraded|clean] [--only ID ... | --all] [--corpus CODE ...]
                              [--input-step STEP] [--device DEV] [--fresh] [--max-error-rate F]
autosqa datagen label extract --run DIR [--fresh]
autosqa datagen label qc      --run DIR
autosqa datagen label list
```

`--on degraded` (default) reads the injector output (step `inject`; `--input-step` to read another
step) and runs, as `steps/label.<id>`, the labelers that some stage-1 dimension of the run reads --
the rule `extract` uses; a configured entry no dimension reads (a clean-corpus ranker such as
`dnsmos`) is listed as skipped in the summary. `--all` runs every entry, `--only ID` exactly the
named ones. The run's dimensions file is checked against the labelers' `provides` first.
`--device` is passed to the model (`cuda:0`, `cpu`; default: CUDA when available; for the NISQA
subprocess it becomes `CUDA_VISIBLE_DEVICES`). Exit status 1 with the reason on stderr for any
configuration or data problem.

## Built-in labelers

| `use` | provides | requires | keys |
|---|---|---|---|
| `nisqa` | `mos`, `noise`, `discontinuity`, `coloration`, `loudness` (scalars, 1-5) | `audio:degraded` | `repo`\*, `weights`\*, `batch_size` (64), `num_workers` (8), `chunk` (4096), `python` |
| `nisqa_tts` | `mos` (scalar, 1-5: naturalness) | `audio:degraded` | same as `nisqa` |
| `stoi` | `stoi` (scalar, 0-1) | `audio:degraded`, `audio:clean` | `extended` (false), `sample_rate` (null), `workers`, `chunksize` |
| `hf_audio_classifier` | `label` (categorical), `score` (scalar, 0-1) | `audio:degraded` | `model`\*, `label_map`\*, `revision` (null), `batch_size` (1) |
| `distillmos` | `distillmos` (scalar, 1-5) | `audio:degraded` | `batching`, `batch_size`, `chunk`, `max_batch_samples`, `max_count` |
| `dnsmos` | `dnsmos_ovrl`, `dnsmos_sig`, `dnsmos_bak` (scalars, 1-5, DNSMOS P.835 via `speechmos`) | `audio:degraded` | `chunk` (paths per speechmos call, 512) |

\* required. Model packages are imported only when the step actually runs: `[datagen]` for DistillMOS,
DNSMOS and STOI (torch, torchaudio, distillmos, speechmos, onnxruntime, pystoi), `[datagen,nisqa]`
for NISQA, `[hf,datagen]` for the classifier. A missing package stops the step with the `pip install`
line to run; nothing is skipped. DistillMOS and DNSMOS take audio at 16 kHz mono (channel mean);
DistillMOS resamples other rates with torchaudio, DNSMOS lets speechmos decode the file.

### NISQA and NISQA-TTS

```yaml
labelers:
  nisqa:     {repo: ../../third_party/NISQA, weights: ../../third_party/NISQA/weights/nisqa.tar, batch_size: 64, num_workers: 16}
  nisqa_tts: {repo: ../../third_party/NISQA, weights: ../../third_party/NISQA/weights/nisqa_tts.tar, batch_size: 64, num_workers: 16}
```

Both run the predictor script of a [NISQA](https://github.com/gabrielmittag/NISQA) checkout
(`git clone` it; code MIT, the weights under `weights/` CC BY-NC-SA 4.0) as a subprocess, `chunk`
clips at a time: a CSV of absolute paths goes in, `NISQA_results.csv` comes out. `repo` and `weights`
are paths relative to the preset file (or absolute). They are two registered labelers rather than
one with a `model:` switch because what a labeler `provides` is fixed per class: `nisqa` reads five
columns, `nisqa_tts` one. `python` names the interpreter of the subprocess when NISQA lives in
another environment than the pipeline.

`--device cuda:N` reaches the subprocess as `CUDA_VISIBLE_DEVICES=N` (`cpu`: an empty string; nothing:
the environment as inherited). A `nisqa_work_*` directory left by a killed call is removed by the
next run (counted in the summary). The two entries are told apart by their output: `nisqa_tts`
pointed at `nisqa.tar` is refused because the results carry the multidimensional columns, `nisqa`
pointed at `nisqa_tts.tar` because they are missing.

The NISQA-TTS model's score depends slightly on the clips it is batched with (they are padded to the
longest one): on identical audio, `batch_size` 64 against 1 moved the naturalness score by 2.7e-4 at the
median and 3.5e-3 at most. Two runs with the same batches agree exactly; compare runs with different
batches at a tolerance of about 5e-3, or use `batch_size: 1` when every last digit must be a function of
the clip alone (as `distillmos` does with `batching: per_clip`). The five-dimensional model shows no such
effect (1e-6).

Rows are matched to clips by file path, never by row order. A clip that is missing from NISQA's
output, or whose value is not a finite number, is a per-clip failure. A non-zero exit status stops
the run and prints the command and the last lines of NISQA's stderr; so do a results file without
the expected columns (wrong weights for this labeler), a row for a file that was not asked for, and
no results file at all. Each call works in its own fresh directory under the step directory, removed
afterwards, so parallel jobs cannot read each other's files.

### STOI

`pystoi` on the clean and the degraded file, as for AutoSQA-1k: both decoded to
float64 at their native rate, multichannel audio averaged, the longer one truncated, `extended:
false`, the raw float stored (rounding is the dimension's `store_decimals`). The two native rates
must agree; a pair that differs is a per-clip failure that says so. If your clean corpus is not
stored at the run's sample rate, set `sample_rate: 16000` to resample both before scoring. A clean
clip (the injector re-encodes the clean file) simply scores about 1.0. STOI compares two files, so
it cannot run `--on clean`.

### A Hugging Face classifier: worked example (emotion)

Any `audio-classification` model of the Hub is one YAML entry. `label_map` is required and must
cover **every** label of the model (`model.config.id2label`); an uncovered model label stops the
step before anything is scored and lists it, so no clip can silently fall out of your label set.
Several model labels may share one target.

```yaml
# preset
labelers:
  emotion:
    use: hf_audio_classifier
    model: superb/hubert-large-superb-er          # labels: neu, hap, ang, sad
    revision: main                                # pin a commit hash for a dataset you publish
    label_map: {neu: neutral, hap: happy, ang: angry, sad: sad}

# dimensions file
- name: emotion
  kind: categorical
  source: emotion.label                           # `emotion.score` is the model's probability (a scalar)
  task_id: Emotion
  question: "Which emotion does the speaker express?"
  params:
    labels: [neutral, happy, angry, sad]
    target: {neutral: "Neutral.", happy: "Happy.", angry: "Angry.", sad: "Sad."}
```

```
autosqa datagen corpus check --run runs/x        # label_map values are checked against params.labels
autosqa datagen label run    --run runs/x --only emotion
```

The audio is decoded by the pipeline (mono, float32) and resampled with soxr to the rate the model's
feature extractor declares, so no `ffmpeg` is needed. With `batch_size: 1` (default) a clip's result
depends on the clip only; larger batches are padded to their longest clip. Two instances with
different models run side by side (`labelers.emotion`, `labelers.accent`). Speaker gender in the
shipped preset is **not** a classifier: it is a manifest column (`source: manifest.gender`); use
this labeler with a gender model when your corpus has no speaker table.

## Failure modes

| You see | Meaning | What to do |
|---|---|---|
| `unknown key(s) [...] for labeler` | a typo under `labelers.<id>` | fix the key (`autosqa datagen label list` shows the accepted ones) |
| `input record(s) do not satisfy requires=...` | a clip lacks the audio or manifest column the labeler needs | the ids are listed; fix the manifest or the injector output |
| `N of M clip(s) failed ..., above max_error_rate` | per-clip failures (listed with reasons) | fix the inputs; raise `max_error_rate` only after reading the reasons (a gate: nothing becomes stale) |
| `is complete but no longer passes its gate(s)` | `max_error_rate` was lowered below what the complete step measured | raise it back, or recompute the failed clips |
| `no NISQA checkout at ...` / `NISQA weights not found` | `repo` / `weights` do not exist | clone NISQA or correct the path |
| `the NISQA predictor exited with status N` | the subprocess crashed; stderr tail shown | usually a missing package in `python`'s environment, or CUDA memory (`batch_size`) |
| `label(s) that label_map does not cover` | the classifier has labels you did not map | map each one (several may share a target) |
| `input step 'label.x' is not usable ... Run: ...` | `extract` needs a labeler that was not run, was killed, or is stale | run the printed command |
| `missing values above data.max_missing` | clips without a value, per dimension, ids listed | fix the labeling, declare `allow_missing: true`, or raise `data.max_missing` to drop them |
| `value(s) were refused by their dimension kind` | a label outside `params.labels`, a non-numeric score | the data is broken; never gated |
| `step 'extract' is stale` (from `label qc`) | configuration or inputs changed after `extract` ran | `label extract --fresh` |
| `FAILED GATES` (from `label qc`) | the labels look cached or degenerate | do not build the dataset before this is understood |
