# Clean corpora and filtering

Everything the pipeline degrades starts as a *clean corpus*: a set of speech clips with a file id, a
path, a duration and whatever else you know about them (speaker, gender, transcript). This guide shows
how to plug in your own corpus, how to extend the two extension points (`CorpusSource`, selection
rule) with a few lines of Python, and lists every configuration key. You do not need to read the
package code to use any of it.

## 1. Bring your own clean corpus

Put your audio anywhere, write one YAML file (`configs/corpora/KOR1.yaml`):

```yaml
code: KOR1                          # letters and digits; becomes part of every clip id; = the file name
language: ko
source: local_dir                   # "any directory of audio files"
audio_root: /data/korean            # absolute, or relative to this file
include: ["**/*.wav", "**/*.flac"]  # globs under audio_root
file_id: relpath                    # relative path without extension; unique by construction
speaker: {regex: "^(?P<speaker>[^/]+)/"}                  # optional: first directory = speaker
metadata_csv: {path: speakers.csv, key: speaker}          # optional: gender, name, ... per speaker; path relative to this file
audio: {sample_rate: 16000, mono: true}                   # enforced when later stages load audio
```

List it under `corpora:` in your preset (`corpora: [../corpora/KOR1.yaml]`, relative to the preset), create a
run and scan:

```bash
autosqa run init --preset my_preset --run runs/x    # copies the corpus file into runs/x/run.yaml (corpora.KOR1)
autosqa datagen corpus scan --run runs/x            # -> runs/x/manifests/KOR1.json
autosqa datagen corpus check --run runs/x           # every dimension source resolvable? (needs `dimensions:` in the preset)
```

`run init` expands every corpus file into `run.yaml`: the file's content (minus `filtering`) under
`corpora.<CODE>` with `audio_root`, `metadata_csv.path` and any `./file.py:Sym` plug-in spec made absolute and
`source_file` recording where it came from, and the `filtering` block under `filtering.<CODE>`. A path that names
an environment variable (`audio_root: ${SPEECH_ROOT}/korean`) is kept as written, in `run.yaml`, in the
manifest and in the fingerprint, and expanded every time it is used: point the variable at a copy of the data
elsewhere and nothing becomes stale (an unset variable is an error naming the key). From then on the steps read only `run.yaml`:
edit those sections there (`autosqa run status` then shows exactly which steps went STALE and which key
changed), or edit the corpus file and run `autosqa run init --force` again. The corpus file itself is not read
by any step.

`manifests/KOR1.json` is the manifest every later stage reads. It is plain JSON, so you can also write
it with any script and skip the scan entirely (see section 7).

## 2. Add a corpus source (a new on-disk layout)

A source is a class with `scan()` (yield one `ClipRecord` per clip) and, if it knows where the audio
comes from, `fetch()`. Save this as `my_sources.py` next to your configs:

```python
from autosqa.datagen.corpus.manifest import ClipRecord
from autosqa.datagen.corpus.sources.base import CorpusSource, probe_duration


class SpeakerDirs(CorpusSource):
    """<audio_root>/<speaker>/<utt>.wav, transcripts in <speaker>/text.tsv"""

    name = "speaker_dirs"

    def scan(self, cfg):
        for path in sorted(cfg.audio_root.glob("*/*.wav")):
            rel = path.relative_to(cfg.audio_root).as_posix()
            meta = {"speaker": path.parent.name}
            yield ClipRecord(file_id=rel[:-4], audio_path=rel, duration=probe_duration(path), meta=meta)
```

and refer to it from the corpus file with the file-path spelling -- no registration needed (the path is
relative to the corpus file, or absolute; every `./file.py:Sym` on this page follows that rule, see
[EXTENDING.md](EXTENDING.md)):

```yaml
source: ./my_sources.py:SpeakerDirs
```

Extra keys your source needs go at the top level of the corpus file; declare them in the class
(`option_keys = frozenset({"subsets"})`, `required_options = ...`) and read them with
`cfg.option("subsets")`. Unknown keys are refused, so typos never pass silently. A table the corpus ships
(a speaker list) is declared in `metadata_tables(cfg)` as a `MetadataCsv` and joined by the scan driver
exactly like `metadata_csv` (section 5), with `max_missing = 0`. Two built-in sources show the full pattern,
including `fetch()`: `autosqa/datagen/corpus/sources/librispeech.py` and `mls_hf.py`.

### A corpus you know from a table (scan before the audio exists)

When the ids and durations of a corpus are known in advance -- a metadata table, a dataset card, an index
of a remote archive -- the corpus can be scanned, scored by labelers that read no audio, and filtered
*before* any audio is downloaded; `corpus fetch` then downloads only the clips that were kept. A source
says so with one class attribute:

```python
class ClipTable(CorpusSource):
    name = "clip_table"
    option_keys = frozenset({"clips_csv"})
    required_options = frozenset({"clips_csv"})
    needs_audio_root = False          # the scan reads only the table; audio_root need not exist yet

    def external_files(self, cfg):    # editing the table makes the scan STALE
        return {"clips_csv": cfg.resolve(cfg.option("clips_csv"), "clips_csv")}

    def scan(self, cfg):
        ...                           # one ClipRecord per row, duration taken from the table

    def fetch(self, cfg, recs):       # optional: download the audio of recs to cfg.audio_root / rec.audio_path
        ...
```

The complete file is [`examples/corpus_sources/clip_table.py`](../examples/corpus_sources/clip_table.py)
(a CSV with `file_id`, `duration` and any other columns, which go into `meta`). With the default
`needs_audio_root = True` the scan refuses a missing `audio_root` before calling `scan()`.

The order of commands is the usual one: `corpus scan` (no audio read), `label run --on clean` with
labelers that need no audio (`requires = frozenset()`, for example scores you already have, see
[labelers.md](labelers.md)), `filter select`, then `corpus fetch`, which calls the source's `fetch()`
with the clips whose file is missing and afterwards opens every selected file and compares its duration
with the table's (tolerance 0.05 s): a wrong duration in the table is caught there. Everything a
`fetch()` needs to know (a download URL, a revision, the number of parallel downloads) is a source
option of the corpus file; note that the options are part of the scan's configuration, so editing one
makes the scan STALE too.

## 3. Add a selection rule

A rule is a function that takes the list of clips and returns the ones to keep. Extra parameters come
from the YAML. Save as `my_rules.py`:

```python
def keep_long_transcripts(clips, min_words=5):
    """Keep clips whose transcript has at least min_words words."""
    return [c for c in clips if len(c.meta.get("transcript", "").split()) >= min_words]
```

and use it in the corpus file's `filtering:` block:

```yaml
filtering:
  labelers: [distillmos]
  rules:
    - {rule: ./my_rules.py:keep_long_transcripts, min_words: 8}
    - {rule: gate, field: distillmos, threshold: 4.0}
    - {rule: top_hours, hours: 100, rank_by: distillmos}
```

A clip is a `ClipRecord` with `file_id`, `audio_path`, `duration` and `meta` (a dict holding the
speaker, gender, transcript and every score the labelers wrote). Rules run in order; each sees what
the previous one kept. Parameter names are checked against the function signature.

## 4. Scan, score, select, fetch, check

| Command | Step directory | Reads | Writes |
|---|---|---|---|
| `datagen corpus scan --run R [--corpus CODE]` | `steps/corpus.scan@CODE` | `corpora.CODE` of run.yaml, audio headers, metadata tables | `manifests/CODE.json` (no `filtering:` block) or `manifests/CODE.scan.json` (with one) |
| `datagen label run --run R --on clean [--corpus CODE] [--only ID]` | `steps/label.<id>@CODE` | the scan records; `labelers.<id>` of run.yaml | one score record per clip, for every id under `filtering.CODE.labelers` ([labelers.md](labelers.md)) |
| `datagen filter select --run R [--corpus CODE]` | `steps/filtering.select@CODE` | scan + label records; `filtering.CODE` of run.yaml | `manifests/CODE.json`, `selection_report.json` |
| `datagen corpus fetch --run R [--corpus CODE]` | `steps/corpus.fetch@CODE` | `manifests/CODE.json`; `corpora.CODE` | downloads missing audio (sources that can), verifies every file opens |
| `datagen corpus check --run R` | -- | manifests + the `dimensions:` file of run.yaml | a preflight report (exit 1 on any problem) |

Every step prints a one-block summary when it finishes (records in/out, hours, thresholds in force, how
many stale progress rows it ignored, notes such as "2 clips (0.01%) have no row in SPEAKERS.TXT").
Anything missing or malformed is an error that lists the offending ids: there are no silent defaults
and nothing is dropped quietly. Re-running a step that is up to date does nothing; editing what a step
read makes it STALE (`autosqa run status` names the key) and it refuses to run until you pass `--fresh`
(which also discards everything downstream). A filtering rule edit only affects `filtering.select`,
never the scan or the labelers. The manifest (and `selection_report.json`) are the step's declared
outputs: delete or hand-edit one and `run status` / `run verify` say so, and re-running the step
regenerates it from its records without recomputing anything.

`selection_report.json` holds the input/output counts and hours, one entry per rule (counts, hours,
effective thresholds such as a computed percentile) and the min/median of every ranking score over
the selected set.

## 5. Corpus file reference

Generic keys (validated by the loader; errors name the key, e.g. `audio.sample_rate`):

| Key | Required | Meaning |
|---|---|---|
| `code` | yes | `^[A-Za-z0-9]+$`; part of every clip id, so never change it after publishing |
| `language` | yes | language tag written into the manifest and the dataset records |
| `source` | yes | `local_dir`, `librispeech`, `mls_hf`, `pkg.mod:Class` or `./file.py:Class` |
| `audio_root` | yes | directory the manifest's `audio_path` values are relative to; relative to this file (made absolute in `run.yaml`), or `${VAR}/...` (kept as written, expanded when used) |
| `audio` | yes | `{sample_rate: int, mono: bool}` -- what later stages enforce when loading |
| `include` | `local_dir` | list of globs under `audio_root` |
| `file_id` | `local_dir` | `relpath` \| `stem` \| `regex:"...(?P<file_id>...)..."` (searched in the relative path) \| `pyfunc:"pkg.mod:func"` (called with the relative path) |
| `speaker` | no | `{regex: "...(?P<speaker>...)..."}` applied to the relative path; must match every file |
| `metadata_csv` | no | `{path, key, format, max_missing}`: columns merged into `meta` by joining `key` (`file_id` or a meta field). `path` is relative to this file. `format` names a `METADATA_TABLES` parser: `csv` (default; `key` is also the key column), `mls_metainfo` (MLS `metainfo.txt`: `gender`), `librispeech_speakers` (`SPEAKERS.TXT`: `gender`, `name`) or `./file.py:parser` -- any format from any corpus, so a `local_dir` corpus of MLS audio joins `metainfo.txt` with `format: mls_metainfo`. A clip without a row gets no columns; they are counted, printed and refused when their fraction exceeds `max_missing` (default `0`; a gate: not fingerprinted, re-evaluated on every run, see [EXTENDING.md](EXTENDING.md)) |
| `filtering` | no | see section 6 |

Source options (top-level keys next to the generic ones):

| Source | Option | Meaning |
|---|---|---|
| `librispeech` | `subsets` (required) | OpenSLR subset names (`train-clean-100`, ..., `test-other`) |
| | `speakers_file` | `SPEAKERS.TXT` relative to `audio_root` (default); `null` = no gender/name. Joined with `max_missing` 0: a speaker missing from the table is an error. To tolerate gaps, set it to `null` and declare the table under `metadata_csv` (`format: librispeech_speakers`) with a `max_missing` |
| | `openslr_url` | where `fetch` streams `<subset>.tar.gz` from (default `https://openslr.org/resources/12`) |
| `mls_hf` | `mls_language` (required) | `german`, `spanish`, `french`, ... (the `mls_<language>` directory on the mirror) |
| | `subsets` (required) | any of `train`, `dev`, `test` |
| | `metainfo` | `metainfo.txt` relative to `audio_root` (default); `null` = no gender. Same rule as `speakers_file` (`format: mls_metainfo` under `metadata_csv` to tolerate gaps) |
| | `hf_url` | mirror base URL (default: the `facebook/multilingual_librispeech` dataset on Hugging Face) |
| | `workers` | parallel tarball downloads in `fetch` (default 4) |

Layouts: `librispeech` expects `<subset>/<spk>/<chapter>/<spk>-<chapter>-<utt>.flac` with
`<spk>-<chapter>.trans.txt` next to the audio; `mls_hf` expects
`<subset>/audio/<spk>/<book>/<spk>_<book>_<utt>.flac` and, optionally, `<subset>/transcripts.txt`.

## 6. The `filtering:` block

The preset's recipe, the same for every corpus:

```yaml
filtering:
  labelers: [distillmos, dnsmos]     # labeler step ids; their fields become meta columns
  rules:                             # applied in order
    - {rule: gate, field: distillmos, threshold: 4.0, op: ">"}      # 1. junk filter
    - rule: balanced_top_hours                                      # 2. best clips first until the budget
      hours: 250                     #    total; split equally over the classes (125 h F + 125 h M)
      rank_by: dnsmos_ovrl
      balance_by: gender
      classes: [F, M]
      cap_hours_per_speaker: null    #    optional limit on what one speaker may contribute
      on_shortfall: error
```

**Swapping the models.** The rules only see field names. To gate with another model and rank with a
third, declare them under `labelers:` in the preset (see [labelers.md](labelers.md)), list their ids
here, and name the fields they write:

```yaml
# preset
labelers:
  utmos: {use: ./my_labelers.py:Utmos}          # provides {"utmos": "scalar"}
  squim: {use: ./my_labelers.py:SquimPesq}      # provides {"pesq": "scalar"}
# corpus file
filtering:
  labelers: [utmos, squim]
  rules:
    - {rule: gate, field: utmos, threshold: 3.5}
    - {rule: balanced_top_hours, hours: 100, rank_by: {pesq: 1.0, utmos: 0.5}, classes: [F, M]}
```

`rank_by: {field: weight, ...}` turns every field into its rank among the clips (0 = worst,
1 = best), so scores on different scales can be combined, and orders by the weighted average.

**Swapping the strategy.** Replace any rule, or the whole list, with your own function (section 3):
`- {rule: ./my_rules.py:my_selection, hours: 100}`.

Without the block the scan is the corpus. With it, `filtering.select` joins the records of
`steps/label.<id>@CODE` for every listed id onto the scanned clips (every clip must have a record in
every labeler, and a score field written by two producers is an error) and applies the rules. A clip a
labeler could not score (its `error` field is set; possible only if you raised that labeler's
`max_error_rate`) never reaches a rule: it is dropped as `unscored`, and its id and reason are printed and
listed in `selection_report.json` (`n_unscored`, `unscored`). The block
lives under `filtering.<CODE>` in `run.yaml` once the run is initialised; rule file parameters such as
`exclude_speakers.csv` are relative to the corpus file.

Built-in rules (`rule:` name) and their parameters:

| Rule | Parameters | Keeps |
|---|---|---|
| `gate` | `field`, `threshold`, `op` (`>` default, `>=`, `<`, `<=`) | clips with `field <op> threshold` |
| `top_hours` | `hours`, `rank_by`, `descending` | sort by `rank_by`, accumulate durations; the first clip that would exceed `hours` is left out and the accumulation stops there |
| `duration_bounds` | `min_sec`, `max_sec` | inclusive bounds |
| `per_speaker_cap` | `n`, `rank_by`, `descending`, `by` (`speaker`) | the `n` best-ranked clips of every speaker |
| `exclude_speakers` | `ids` and/or `csv` (a CSV with a `by` column), `by` | everything but those speakers |
| `balanced_top_hours` | `hours` (total), `rank_by` (a field or `{field: weight}`), `balance_by` (`gender`), `classes` (default: every value seen), `cap_hours_per_speaker` (`null`), `speaker_field` (`speaker`), `on_shortfall` (`error` \| `equalize` \| `take_available`), `descending` | `hours` split equally over the classes. All clips in one global order (best first, ties by `file_id`); a clip is skipped when its class has its share or its speaker would exceed the cap; a class may overshoot its share by less than one clip. It first checks that every class can supply its share: `error` stops and says how much is missing, `equalize` lowers every class to what the scarcest one has, `take_available` lets the short class keep what it has |
| `chain` | `rules` | a nested rule list |

For `top_hours` and `per_speaker_cap`, `rank_by` may be a list (`[dnsmos_ovrl, distillmos]`): the first
field a clip carries counts. A clip that lacks a field a rule needs is an error listing the ids -- if a
score is missing, the labeler that writes it is probably not listed under `labelers`.

**Speaker concentration.** Without `cap_hours_per_speaker`, a corpus with few, prolific speakers can
end up dominated by them. Measured with the preset recipe (gate 4.0, DNSMOS ranking, 83.5 h per
gender) on the scored Multilingual LibriSpeech pools:

| per-speaker cap | German | French | Spanish |
|---|---|---|---|
| none | top speaker 17.5% of the set, 74-86 speakers per gender | 18.5%, 43-57 | 34.2%, 33-34 |
| 12 h | 7.2%, 79-92 | 7.2%, 54-65 | 7.2%, 43-49 |
| 5 h | 3.0%, 91-99 | not enough hours | not enough hours |

LibriSpeech (2,000+ speakers) is unaffected. The rule reports `tightest_feasible_cap_hours`, the
smallest cap at which each class can still supply its share.

**Cost.** Every labeler listed here scores every scanned clip, so on a very large corpus it pays to hand
`datagen corpus scan` a pre-selected subset rather than the whole corpus.

## 7. The manifest (zero-code entry point)

```json
{
  "code": "KOR1", "language": "ko", "audio_root": "/data/korean",
  "audio": {"sample_rate": 16000, "mono": true},
  "clips": [
    {"file_id": "spk1/a001", "audio_path": "spk1/a001.wav", "duration": 3.21,
     "meta": {"speaker": "spk1", "gender": "F", "transcript": "..."}}
  ]
}
```

Only `file_id`, `audio_path` and `duration` are required per clip; `meta` is free. Write this file to
`runs/<run>/manifests/<CODE>.json` yourself and the rest of the pipeline uses it as is (the corpus must
still be listed under `corpora:`, so that `run.yaml` knows its code, language and `audio_root`). A `.sha256`
sidecar is written next to generated manifests and checked on read; a hand-written manifest needs
none. `datagen corpus fetch` will download the audio for `librispeech` and `mls_hf` corpora from such a
manifest (it needs `meta.subset`, and for MLS `meta.speaker` / `meta.book`), then verifies that every
file opens and that its duration matches the manifest. `fetch` requires the manifest's `audio_root`
(absolute, or relative to the manifest file's directory) to resolve to the same directory as the corpus's
`audio_root`: the manifest says where its paths are relative to, the corpus says where the source may
write, and every later stage must read the audio from one place. `inject` makes the same check, and `inject`
and the labelers both take the clean root from `corpora.<CODE>.audio_root` of `run.yaml` (one helper,
`corpus_audio_root`), so the two can never disagree on where a clip's clean audio is.

## 8. Preflight: `datagen corpus check`

Before any audio is touched, `check` resolves every dimension `source` of the run's dimensions file
(the `dimensions:` key of the preset, relative to the preset; a run without one cannot be checked):
`manifest.<column>` must be present on every clip of every corpus (coverage 1.0), unless the dimension
declares `allow_missing: true`; a dimension with a closed label list must see only those labels. The
report lists the offending clip ids. Labeler sources (`nisqa.mos`, ...) are checked by the labeling
stage's own preflight.

## 9. The AutoSQA-1k corpora

`configs/corpora/{LS,MLSEN,MLSDE,MLSES,MLSFR}.yaml` apply the recipe of section 6 with budgets
of 250 h (LibriSpeech, MLS English) and 167 h (MLS German, Spanish, French), 1,001 h in total. Their
`audio_root` is `${AUTOSQA_DATA}/<corpus>`: set `AUTOSQA_DATA` to the directory holding your copies of
LibriSpeech / MLS (the official OpenSLR layouts) and run scan, the two labelers, select, fetch.
