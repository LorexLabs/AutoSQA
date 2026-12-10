# Injection: mixing noise and applying distortions

The `inject` step turns clean speech into the degraded audio of the dataset and writes down, exactly, what it
did: for every clip the list of injected *events* (what, from when to when, how strong, from which noise file).
Those events are the ground truth the rest of the pipeline is built on. Two things are pluggable, each with
"one small Python class + one YAML line": **distortions** (what is done to a span of the clip) and
**placements** (where a noise clip goes and which part of it is used). You never edit pipeline code to add one.

```
autosqa datagen inject list       [--run runs/x]        # registered distortions / placements and their parameters
autosqa datagen inject run        --run runs/x          # manifests + noise plan -> steps/inject/{records.jsonl, audio/}
autosqa datagen inject verify     --run runs/x          # gates -> reports/inject_verify.json, exit status 1 on failure
autosqa datagen inject trim-stats --run runs/x          # what a grid of trimming settings WOULD inject (no audio written)
```

## Add your own distortion in twenty lines

Put a class in any Python file, say `my_distortions.py` next to your preset:

```python
import numpy as np
from autosqa.datagen.distortion import Distortion

class TelephoneBand(Distortion):
    name = "Telephone band"                     # the label written into the events, the targets and the metrics
    span = (0.4, 0.9)                           # default span as a share of the clip; None = the whole clip
    defaults = {"low_hz": 300.0, "high_hz": 3400.0}     # the YAML parameters you accept, with their defaults

    def apply(self, seg, ctx):                  # seg: float32 mono samples of the span; ctx.sr, ctx.rng, ctx.clip
        high = self.params["high_hz"] * ctx.rng.uniform(0.9, 1.0)      # ctx.rng: the clip's own random stream
        spectrum = np.fft.rfft(seg)
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / ctx.sr)
        spectrum[(freqs < self.params["low_hz"]) | (freqs > high)] = 0.0
        out = np.fft.irfft(spectrum, n=len(seg)).astype(np.float32)
        return out, {"low_hz": self.params["low_hz"], "high_hz": round(high, 1)}    # -> the event's "params"
```

(The same file ships as [`examples/distortions/telephone_band.py`](../examples/distortions/telephone_band.py).)
Enable it with one line in your preset. The path is relative to the preset (`run init` makes it absolute), or
absolute; the three spellings of `use` are explained in [EXTENDING.md](EXTENDING.md):

```yaml
distortion:
  subtypes:
    - {use: Pitch}                                                      # a built-in with its default parameters
    - {use: ./my_distortions.py:TelephoneBand, low_hz: 200, span_ratio: [0.5, 1.0]}
```

That is all. The distorted clips now carry `{"type": "Distortion", "label": "Telephone band", "start": ..,
"end": .., "params": {"low_hz": 200, "high_hz": 3312.4}}`. A dimension declared with `label_space: {from:
distortions}` takes the names of the distortions listed under `distortion.subtypes` as its closed vocabulary:
`label extract` refuses (listing the clip ids) any event whose label is not in it, so a renamed class or a
hand-written injector record never puts an unknown label into the dataset, and that list is part of `extract`'s
fingerprint. Editing `my_distortions.py` later makes the step STALE (the file is fingerprinted), so old audio can
never be mistaken for new.

A placement is even smaller ([`examples/placements/start_of_clip.py`](../examples/placements/start_of_clip.py)):

```python
from autosqa.datagen.distortion import Span

class StartOfClip:
    def __init__(self, max_seconds: float = 3.0):           # keyword arguments = the YAML parameters you accept
        self.max_seconds = float(max_seconds)

    def place(self, speech_dur, noise, sr, rng):             # noise: the whole noise clip, mono float32 at sr
        n = min(len(noise), int(min(self.max_seconds, speech_dur) * sr))
        offset = rng.randint(0, len(noise) - n)              # which part of a longer noise clip is used
        return Span(start_sec=0.0, end_sec=n / sr, src_offset=offset, src_len=n)
```

```yaml
noise:
  placement: {use: ./my_placements.py:StartOfClip, max_seconds: 2.0}
```

## What happens to one clip

1. **Cell.** A per-clip random stream is seeded with `"<run.seed>:<file_id>"`. Its first draw decides the cell
   according to `cells:` -- `clean`, `noise_only`, `distortion_only` or `noise_and_distortion`. The sampling plan
   (`datagen noise plan`, [noise_pool.md](noise_pool.md)) makes the very same draw, which is how it knows the
   noisy clips in advance. The plan is authoritative: a clip without a plan row gets no noise.
2. **Load.** The clean file is decoded, averaged to mono and resampled to `run.sample_rate` when needed.
3. **Noise** (when the cell says so). The planned noise clip is loaded the same way and handed to the
   placement, which returns *where* it goes and *which slice* is used. The SNR is drawn uniformly from
   `noise.snr_db`. Both levels are **gated RMS** values: the RMS over the 10 ms frames that lie within
   `|snr_gate_rel_db|` dB of the loudest frame of, respectively, the speech segment and the noise slice. (A plain
   RMS averages silence in, so a mostly quiet noise clip would be amplified until its loud moments sit far above
   the label.) The slice is scaled to that SNR and added; if the mixed segment exceeds full scale it is divided
   by its peak.
4. **Distortion** (when the cell says so, after the noise). One of the enabled distortions is chosen: the entry
   with the largest `sha1("<seed>:<file_id>:<name>")` wins, so adding or removing a subtype only moves the clips of
   *that* subtype. A span is drawn from its `span_ratio` and the distortion replaces that span.
5. **Write.** The clip is peak-normalised only if it exceeds full scale, and written as 16-bit FLAC to
   `steps/inject/audio/<CODE>/<clip_id>.flac`. **Every** clip is written, clean ones included (decoded and
   re-encoded, sample for sample), so the audio directory is self-contained and every record has an `audio_hash`.

Each clip has its own random stream, so the result does not depend on the number of workers, on the order of
processing, or on which other clips are in the run.

## YAML reference

### `cells`

| Key | Required | Meaning |
|---|---|---|
| `clean`, `noise_only`, `distortion_only`, `noise_and_distortion` | yes, all four | Shares of the clips; each in [0, 1], and they must sum to 1. With no share for noise the `noise:` section and the noise steps are not needed; likewise for `distortion:`. |

### `noise`

| Key | Required | Default | Meaning |
|---|---|---|---|
| `snr_db` | yes | -- | `[lo, hi]` in dB; the SNR of an event is uniform in it (2 decimals) |
| `snr_gate_rel_db` | yes | -- | gate of the level measurement, dB under the loudest frame (e.g. `-40.0`) |
| `placement` | yes | -- | `{use: <placement>, ...its parameters}` (`PLACEMENTS` registry) |
| `max_unplaceable` | no | `0` | fraction of the planned noise events that may be dropped because the placement rejected every attempt (see *Stricter trimming*); anything above stops the step. A gate: not fingerprinted, so raising it afterwards makes nothing stale; re-evaluated on every run |

### `noise.placement` with `use: trim_to_content`

The built-in rule: *the event lasts as long as the noise clip's own sound*. The clip is trimmed to its content
(first to last frame within `|trim_rel_db|` dB of its loudest frame, plus `trim_pad` s on either side). If the
trimmed clip is shorter than the utterance it is used whole and only its position is drawn; if it is longer,
the event covers `uniform(long_source_ratio) x utterance` and the slice is cut from a random offset. There is
no tiling and no minimum duration.

| Key | Required | Default | Meaning |
|---|---|---|---|
| `trim_rel_db` | yes | -- | a 10 ms frame this far under the clip's loudest frame counts as silence (negative) |
| `trim_pad` | yes | -- | seconds kept on either side of the content, so onsets and decay tails survive |
| `long_source_ratio` | yes | -- | `[lo, hi]`, share of the utterance covered by a noise clip longer than the utterance. Always taking the whole utterance would pin those onsets at 0 and reward "the noise covers everything" as a blind answer |
| `safety_min` | no | `0.05` | guard against an empty slice, seconds; not a musical minimum |
| `frame` | no | `0.010` | frame length of the level measurement, seconds |
| `retrim_slice` | no | `false` | after the slice is chosen, cut its own quiet head and tail (no pad) so that the event describes the audible part only; consumes no random draw |
| `min_active_ratio` | no | `0.0` | required share of active frames in the final slice; a rejected clip is re-drawn |
| `max_redraws` | with `min_active_ratio > 0` | -- | how many times a rejected placement is drawn again (from a separate random stream) before the clip is reported as unplaceable |

### `distortion`

| Key | Required | Default | Meaning |
|---|---|---|---|
| `subtypes` | yes | -- | the enabled distortions, a list of entries (below); their names must be unique |

One entry of `subtypes`:

```yaml
- {use: Reverberation, min_rt60: 0.8, max_rt60: 2.0, span_ratio: [0.2, 0.6]}
```

`use` selects the class -- a built-in name, `pkg.mod:Class` or `./file.py:Class`; one key for built-ins and
plug-ins alike, as in every other slot of the pipeline. The **label** written into the data is the class's
`name`, not the YAML. `span_ratio: [a, b]` overrides the class's default span (`null` = the whole clip). Every
other key is a parameter of the class; an unknown key is an error that lists the accepted ones. A bare string
(`- Pitch`) is shorthand for `{use: Pitch}`.

### `inject`

| Key | Default | Meaning |
|---|---|---|
| `verify` | see *Verification* | thresholds of `datagen inject verify`; not part of the step's fingerprint |

Everything the computation needs is **required**: there are no built-in fallback values for ratios, SNR range,
gate or trimming, and a missing key is an error naming the key. Defaults exist only for switches whose default is
the clean behaviour.

## Built-in distortions

`autosqa datagen inject list` prints this table from the code. Spans are shares of the clip duration.

| `use` / label | What it does | Parameters (defaults) | Span | Needs |
|---|---|---|---|---|
| `Pitch` | pitch shift up or down (coin flip, then the amount) | `min_semitones_abs` 1.5, `max_semitones_abs` 4.0, `method` `signalsmith_stretch` | 0.5-1.0 | audiomentations |
| `Reverberation` | simulated room with a target RT60; the tail beyond the span is cut | `min_rt60` 0.8, `max_rt60` 2.0 | 0.2-0.6 | audiomentations, pyroomacoustics |
| `Muffled` | low-pass filter, random cutoff | `min_cutoff` 500, `max_cutoff` 1500 (Hz) | 0.3-0.8 | audiomentations |
| `Clipping` | hard clipping at a percentile of the span's amplitudes | `min_pct` 10, `max_pct` 30 | 0.1-0.4 | audiomentations |
| `Packet Loss` | bursty frame loss (Gilbert-Elliott chain) with concealment | `frame_ms_choices` [10, 20, 40, 60], `gilbert_elliott` {`p_enter_bad` 0.05, `p_exit_bad` 0.5}, `concealment` `repeat` \| `noise` \| `zero` | 0.2-0.5 | -- |
| `Vocoder artifacts` | mel spectrogram -> Griffin-Lim re-synthesis, peak-matched | `n_fft` 1024, `hop` 256, `n_mels` 80, `n_iter` 32 | 0.5-1.0 | librosa |
| `Monotone prosody` | WORLD analysis, F0 deviations from the mean x `f0_var_alpha`, re-synthesis | `f0_var_alpha` 0.4 | 0.5-1.0 | pyworld |
| `Mechanical/electric` | bit-depth reduction + ring modulation | `bit_depth` 6, `ring_freq_min` 50, `ring_freq_max` 200, `ring_mix` 0.5 | 0.3-0.8 | -- |

All optional libraries come with `pip install 'autosqa[datagen]'`. A missing one stops the run in `setup()`,
before any audio is written, with a message naming the package and the extra; a distortion is never skipped
silently (a clip labelled "Monotone prosody" has been through WORLD).

Notes on the packet-loss model: the loss rate is not a parameter. It emerges from the two transition
probabilities and is reported per event as `params.packet_loss_rate`.

## Writing a distortion: the details

* **`name`** is the label everywhere downstream. It is checked when the class is defined: it must survive the
  round trip through a target line `Distortion (1.0s–2.5s): <name>`, so no `:`, no trailing `(...)` group, no
  `, SNR`, one line. Two enabled distortions may not share a name.
* **`span`**: `(lo, hi)` shares of the clip, `0 < lo <= hi <= 1`, or `None` for the whole clip. The run can
  override it per entry with `span_ratio`.
* **`defaults`**: accepted parameters and their defaults; `REQUIRED` (from `autosqa.datagen.distortion`) marks a
  parameter without a default. The merged values are in `self.params`. Alternatively write your own `__init__`
  with explicit keyword arguments; the YAML keys are then checked against its signature. Validate values in
  `__init__` and raise `ConfigError`: the step builds every enabled distortion before it touches any audio.
* **`setup()`** runs once per worker process. Import optional libraries there with
  `require_backend("librosa", needed_by="the X distortion")`.
* **`apply(seg, ctx)`** gets the float32 mono samples of the span and a context: `ctx.file_id`, `ctx.sr`,
  `ctx.clip` (the whole clip, read-only), `ctx.start` / `ctx.end` (sample indices of the span), `ctx.rng`. Return
  `(samples, params)`; `params` becomes the event's `params` (numpy scalars are converted). Non-finite samples
  are an error.
* **`length`**: `"preserve"` (default) -- the output must have exactly the input's length, anything else is an
  error naming the clip. `"pad_or_trim"` -- a longer output is cut to the span (a reverberation tail), a shorter
  one replaces only the beginning of the span; use `match_length(out, len(seg))` when you want zero padding.
* **Randomness**: draw from `ctx.rng` only. It is the clip's own stream -- in fact the generator behind Python's
  global `random` module, seeded per clip, so a library that calls `random.uniform(...)` internally takes part in
  the same stream. `numpy.random` is seeded per clip as well, right before `apply`. Both global states are
  restored after the clip. A library that keeps a generator of its own (librosa's Griffin-Lim, the ray tracer
  of pyroomacoustics) is not covered by either: give it `derived_seed(ctx, self.name)` from
  `autosqa.datagen.distortion.base` -- a per-clip integer that consumes no draw -- as the built-in `Vocoder
  artifacts` and `Reverberation` do. Without it the same clip comes out differently on every run.

## Writing a placement: the details

`place(speech_dur, noise, sr, rng)` returns `Span(start_sec, end_sec, src_offset, src_len)`: the slice
`noise[src_offset : src_offset + src_len]` is mixed in from sample `int(start_sec * sr)` on, and `end_sec` must
equal `start_sec + src_len / sr` to the millisecond. A slice that does not lie inside the noise clip, or an event
that does not lie inside the speech clip, is an error naming the placement. Draw from `rng` only.

Two optional hooks: `setup(dsp)` receives the run's level-measurement backend once per worker
(`dsp.content_bounds`, `dsp.active_frames`, `dsp.gated_rms`); `accept(noise_slice, sr) -> bool` together with an
integer attribute `max_redraws` lets the step draw a rejected placement again. Re-draws come from the separate
stream `random.Random("<seed>:<file_id>:placement")`, so the clip's main stream -- SNR, distortion, everything
after -- is the same whether or not a re-draw happened.

## Stricter trimming: keeping only what is audible

With the reference values (`trim_rel_db: -40`, `trim_pad: 0.30`) an injected slice can still carry up to 0.3 s of
near-silence at either end, and a slice cut at a random offset from a long clip can start or end in a quiet
passage. The labelled interval is then longer than what a listener hears, which costs event-boundary accuracy in
models trained on it. Three knobs address this, all parameters of `trim_to_content` and all off by default:
a smaller `trim_pad` / a higher `trim_rel_db`; `retrim_slice: true`; `min_active_ratio` with `max_redraws`
(and `noise.max_unplaceable` for the clips that still fail: they are counted, listed in the step summary, marked
`dropped: ["noise:unplaceable"]` in their record, and stop the step when their share exceeds the limit).

Measure before choosing:

```
autosqa datagen inject trim-stats --run runs/x --n 2000 --rel-db -40 -30 -20 --pad 0.3 0.1 0
```

For a sample of plan rows this runs the placement exactly as the step would (same random stream), once per grid
cell of `trim_rel_db` x `trim_pad` x `retrim_slice`, and reports, for the slices that *would* be injected, the
quiet time at the beginning and end (`lead_sec`, `trail_sec`, against `--measure-rel-db`, default -40 dB under the
slice's loudest frame), their share of the slice, the active ratio and the event duration -- as a table and as
`reports/inject_trim_stats.json`. It decodes each sampled noise clip once and writes no audio.

## The record

`steps/inject/records.jsonl`, one record per manifest clip in corpus order, then manifest order:

`file_id, clip_id, corpus, language, split, cell, audio_path, duration, meta{}, degraded_path, audio_hash,
events[], dropped[]` -- described field by field in [dataset_records.md](dataset_records.md). Two remarks:
`cell` names what the clip actually contains; `dropped` is normally `[]` and otherwise lists planned noise that
was not applied (`noise:unplaceable`). A clip that draws noise but has no row in the plan is an error of the step
(ids listed), never a silently clean clip.

```json
{"type": "Noise", "start": 1.25, "end": 4.1, "snr": 3.42, "label": "Rain", "category": "Natural sounds",
 "label_id": "/m/06mb1", "source": "fsd50k", "noise_clip_id": "fsd50k:12345",
 "src_path": "dev_audio/12345.wav", "src_start": 0.3, "src_dur": 2.85}
{"type": "Distortion", "start": 0.8, "end": 3.9, "label": "Clipping", "params": {"percentile_threshold": 22}}
```

`src_path` is the catalog's `file_path`, relative to the `root` of the source named in `source` (never absolute; `inject` refuses a catalog that says otherwise);
`src_start` / `src_dur` are seconds in that file's own timeline, so re-opening the file there yields exactly the
audio that was mixed in.

## Running it

```
autosqa datagen inject run --run runs/x [--workers N] [--shard i/n] [--fresh]
```

* `--workers` (default: usable CPUs - 2) worker processes, spawned; each loads the DSP libraries once.
* `--shard i/n` processes every n-th clip into `progress.<i>.jsonl` (one invocation per node); when all shards
  are done, run the command once more without `--shard` to merge them and complete the step.
* Resume is automatic: finished clips are kept, a changed configuration, plan, manifest or plug-in file makes
  the step STALE, and only `--fresh` discards it (together with every step computed from it). See `autosqa run
  status` / `autosqa run verify --audio` (re-hashes every FLAC against `audio_hash`).
* The step ends with a summary: clips per cell, noise events, distortions per subtype, unplaceable clips,
  audio written (files, hours), workers.

## Verification

`autosqa datagen inject verify --run runs/x` checks, per corpus, that the injection rule held. Every threshold is
a key under `inject.verify`:

| Gate | Fails when | Keys (defaults) |
|---|---|---|
| 1 dropped noise | more than `max_dropped` clips have a non-empty `dropped` | `max_dropped` 0 |
| 2 span vs source | an event is longer than its noise clip (repetition) | `tolerance_sec` 0.001 |
| 3 span vs speech | an event is longer than the speech clip | `tolerance_sec` |
| 4 event fields | an event lacks a field of the final schema, carries another one, or names a clip that is not in the catalog | -- |
| 5 silence in the slices | of `silence_sample` random events re-opened at `src_path[src_start : +src_dur]`, the median share of quiet leading (or trailing) frames exceeds `silence_max_median`, or more than `silence_max_unreadable` could not be measured | `silence_sample` 400, `silence_seed` 0, `silence_rel_db` -40.0, `silence_max_median` 0.25, `silence_max_unreadable` 0 |
| 6 full coverage | the share of events covering >= `full_cover_ratio` of their clip reaches `full_cover_max_pct` % | 0.98, 2.0 |
| 7 onset at zero | the share of events starting within `onset_sec` reaches `onset_max_pct` % | 0.05, 3.0 |

The report also prints the distribution of event durations. Whether the expert-model scores are worse on noisy
clips is a labeling check: `autosqa datagen label qc` ([labelers.md](labelers.md)).

## Failure modes

| Message | Cause | Fix |
|---|---|---|
| `missing required key (noise.snr_db)` and similar | a key the computation needs is absent | add it; nothing has a hidden default |
| `the four cells must ... sum to 1` | `cells` do not add up | fix the shares |
| `missing required key 'use' (found 'name: Pitch' ...)` | an entry selects its class with `name:` | write `use: Pitch` |
| `unknown key(s) [...] for distortion 'X'; accepted: [...]` | typo, or a parameter the class does not have | see `datagen inject list` |
| `... needs the Python package 'pyworld' ... pip install 'autosqa[datagen]'` | optional library missing | install the extra, or disable that distortion |
| `input step 'noise.plan' is not usable` | the noise steps have not run, or are stale | `datagen noise catalog / split / plan` |
| `the sampling plan is frozen to the corpora [...]` | corpora changed after planning | re-run `datagen noise plan` |
| `N file id(s) occur in two corpora` | later steps join records by `file_id` | make the ids unique (e.g. `file_id: relpath` under distinct roots) |
| `N clean audio file(s) not found` / `planned noise file(s) not found` | audio missing on disk; checked before anything is processed | stage the audio |
| `clip 'X' (...): <Error>` with a traceback | processing that clip raised; the batch was not recorded | fix the cause, run again: finished clips are kept |
| `could not be given their planned noise` | the placement rejected every attempt (`min_active_ratio`) | relax the placement, or allow a share with `noise.max_unplaceable` |
| `step 'inject' is stale ...` | configuration, plan, manifest or plug-in file changed | `--fresh` (also discards the labels computed from the old audio) |
