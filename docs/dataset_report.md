# Dataset report: statistics, figures and a datasheet

`autosqa datagen report` describes a finished run: how many clips and hours per corpus, language, split and
cell, how each dimension is distributed, which events were injected, how long the descriptions are, how the
clips spread over speakers -- and a datasheet with these numbers filled in, for the people who will use the
dataset. It reads the records only (no audio), so it runs in seconds on any machine.

## Do it yourself

```bash
autosqa datagen report --run runs/my_run              # the final dataset records
autosqa datagen report --run runs/my_run --from extract   # a run without descriptions
pip install 'autosqa[report]'                         # matplotlib, for the figures (optional)
```

```
runs/my_run/reports/dataset_stats.json     every number, for your own scripts and plots
runs/my_run/reports/dataset_stats.md       the same as tables
runs/my_run/reports/datasheet.md           the datasheet; fill every "TODO:" line and "TODO(<config key>)" value
runs/my_run/reports/figures/*.png          the figures (skipped, and said so, without matplotlib)
```

```python
import json
stats = json.load(open("runs/my_run/reports/dataset_stats.json"))
print(stats["totals"]["hours"], stats["by"]["language"]["en"]["clips"])
print(stats["dimensions"]["noise_event"]["labels_top"][:5])
```

## What is computed

Everything is driven by the dimensions file, so a dimension you add appears without code.

| Key of `dataset_stats.json` | Content |
|---|---|
| `totals` | clips, hours, clip-duration distribution and a 1 s histogram |
| `by.corpus` / `by.language` / `by.split` / `by.cell` | clips, share and hours of each value |
| `cross.corpus_split`, `cross.language_cell` | clip counts of the two cross tables |
| `dimensions.<name>` (scalar) | distribution (`n, mean, std, min, p05, p25, median, p75, p95, max`), a 20-bin histogram over `params.range`, the mean per cell and per language |
| `dimensions.<name>` (categorical) | value counts and shares, per corpus and per language (the gender balance, with the shipped dimensions) |
| `dimensions.<name>` (event) | events, clips with one or more, events per clip and per split, the `--top` most frequent labels and the long tail summed up (`labels_tail`: how many labels and events), `category` and `source` counts when the events carry them, event-length and SNR distributions and histograms, and per language the events by `category` (or by label) |
| `dimensions.<name>` (text) | word-count distribution and histogram, per language |
| `correlations` | Pearson correlation between the scalar dimensions |
| `event_cooccurrence` | for each pair of event dimensions, the clips holding both, by group |
| `speakers.<corpus>` | speakers, clips per speaker, the share of the ten largest speakers, the Gini coefficient of clips over speakers, the hours of the largest speaker and the Lorenz curve; from the manifest column `speaker` (`no_speaker` lists corpora without one) |
| `noise_pool` | noise clips per noise split (when `noise.split` exists) |

## The figures

`01_composition` (clips, hours and cell mix per language), `02_<categorical>` (each categorical dimension per
corpus and language), `03_duration`, `04_scalars` (a histogram per scalar dimension with its mean per cell),
`05_<event>_labels` (top labels, groups per language), `06_<event>_snr`, `07_cooccurrence`,
`08_correlations`, `09_<text>_words`, `10_speakers` (speakers per corpus, Lorenz curves). They are drawn from
`dataset_stats.json` alone (`autosqa.datagen.report.figures.write_figures(stats, out_dir)`), so you can redraw
them elsewhere.

## The datasheet

`datasheet.md` follows "Datasheets for Datasets" (Gebru et al.): motivation, composition, collection process,
labeling, uses, distribution, maintenance. The pipeline fills in what it knows: the numbers above, the speech
corpora and noise sources named in `run.yaml` with their licence, the selection rules, the cell probabilities,
the SNR range, the distortions, the labelers and the dimensions they fill, and the description model. The
licence comes from the source class: the built-in `librispeech`, `mls_hf`, `fsd50k`, `esc50` and `urbansound8k`
sources declare theirs; for any other source (a `local_dir` corpus, a `csv_dir` noise pool) the line reads
`TODO: licence of '<source>'`. A source class of your own declares it with a class attribute:

```python
class MyCorpus(CorpusSource):
    name = "my_corpus"
    licence = "CC BY 4.0"
```

Lines a person must write start with `TODO:` -- the purpose of the dataset, intended and out-of-scope uses,
the licence of the released data, whether a labeler's model licence restricts its outputs, maintenance. A value
the datasheet reads from `run.yaml` that is not there (a corpus without `language`, a noise source without
`root`, a backend without `model`, ...) is written as `TODO(<config key>)`, never guessed. The command prints how
many TODOs remain; search for `TODO` before release.

## Command line

```
autosqa datagen report --run DIR [--from dataset|extract] [--top N] [--no-figures]
```

`--top` (default 20) is the number of labels listed per event dimension before the tail. The command is not a
step: it writes `reports/` every time it runs and never makes anything STALE.

## Failure modes

| You see | Meaning | What to do |
|---|---|---|
| `input step 'dataset' is not usable: not built` (or `its status is ...`) | the run has no finished `dataset` | finish it, or `--from extract` |
| `input step 'dataset' is not usable: STALE: ...` (also for `inject`) | the configuration changed since the records were made (the message names the key or file); the numbers would describe records the configuration no longer produces | re-run what `autosqa run status DIR` marks STALE, then report again; nothing was written |
| `record(s) have no 'inject' record` | the records do not belong to this run's injector output | re-run the steps below `inject` |
| `figures skipped: matplotlib is not installed` | the tables and the datasheet are complete; only the PNGs are missing | `pip install 'autosqa[report]'` and run again |
