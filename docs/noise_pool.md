# Bring your own noise pool

The pipeline mixes *noise clips* into clean speech. All it needs from you is a **labelled noise pool**: audio files,
each with a label string. Where the clips come from, what the labels mean, how clips are split and how they are drawn
are four pluggable slots; each has a built-in you can use as is, and each can be replaced with ~20 lines of Python
that you reference from YAML by file path. You never have to touch the pipeline's code.

## 1. A working pool in one preset

Put your audio under one directory and describe it with one CSV (`clip_id,path,label`; `path` relative to the
directory). A preset then names that pool and the clean corpus the noise will be mixed into (the noise steps do
not read the dimensions file or the labelers):

```yaml
run: {seed: 42, sample_rate: 16000}
corpora: [MYCORPUS.yaml]                      # one corpus file per clean corpus, relative to this file
dimensions: my_dimensions.yaml               # what the dataset says about a clip
labelers: {}                                  # expert models (configs/examples/my_preset.yaml lists them)
cells: {clean: 0.20, noise_only: 0.35, distortion_only: 0.20, noise_and_distortion: 0.25}
noise_prep:
  pool:
    sources:
      - {use: csv_dir, root: noise/mypool, table: clips.csv}    # root: relative to the run dir, or ${NOISE_ROOT}/mypool
  split: {use: random_by_clip, ratios: [0.8, 0.1, 0.1], seed: 42}
  plan:
    label_space: {use: flat, table: null}                        # vocabulary = the labels in clips.csv
    sampling: {use: balanced_sqrt, sqrt_exponent: 0.5, reuse_cap: 15, seed: 42, exclude: null, corpus_codes: [MYCORPUS]}
speech_split: {ratios: [0.9, 0.05, 0.05], seed: 42}   # top level: shared by `noise plan` and `inject`
```

The starter project in `configs/examples/` (`my_preset.yaml`) contains this pool as part of a complete
dataset recipe, with `MYCORPUS.yaml` (a `local_dir` corpus: a directory of `<speaker>/<utterance>.wav`, see
[corpus_and_filtering.md](corpus_and_filtering.md)), `speakers.csv` and `my_dimensions.yaml`. Copy the folder,
edit the marked lines, and run the noise steps:

```
autosqa run init --preset my_preset.yaml --run runs/demo     # expands the preset and the corpus file into runs/demo/run.yaml
autosqa datagen corpus scan   --run runs/demo                # -> runs/demo/manifests/MYCORPUS.json, the speech manifest
autosqa datagen noise catalog --run runs/demo                # reads clips.csv, probes every file, validates
autosqa datagen noise split   --run runs/demo                # train / val / test per clip
autosqa datagen noise plan    --run runs/demo --dry-run      # predicted events per label, nothing written
autosqa datagen noise plan    --run runs/demo                # which noise clip each noisy speech clip gets
```

Each command is a resumable step writing `runs/demo/steps/<step>/records.jsonl` plus a human CSV
(`catalog.csv`, `split.csv`, `plan.csv`). The plan reads `manifests/<CODE>.json` of every corpus under
`corpora:`; `datagen corpus scan` writes it (`datagen filter select` does, for a corpus with a `filtering:` block),
and `sampling.corpus_codes` must list exactly those codes. Optional CSV columns of the pool: `category` (a coarse
family written into the plan), `group_id` (the source recording, e.g. the takes of one recording; recorded in the catalog),
`label_id` (a stable id behind the label); any other column is kept in the catalog's `extra`.

Everything is checked and nothing is skipped silently: a duplicate `clip_id`, an empty label, a file that is missing
or cannot be opened, a label the label space does not know, an exclusion id that is not in the catalog (or an empty
one), a corpus without a manifest, a split that has speech clips to serve but no noise clips left -- each stops the
step with a message naming every offending id.

## 2. Replacing a slot with your own Python

Every `use:` value accepts three spellings: a built-in name (`csv_dir`), a dotted module path (`mypkg.noise:MySource`),
or a file path (`./my_noise.py:MySource`, relative to the preset, or absolute). Put the
class in a file and point the YAML at it; no registration step is needed (see [EXTENDING.md](EXTENDING.md)).

### A noise source (`sources[].use`)

A source turns whatever you have on disk into `NoiseClip` records. This one reads a directory laid out as
`<label>/<file>.wav`:

```python
# my_noise.py
from pathlib import Path
from autosqa.datagen.noise_prep.types import NoiseClip, NoiseSourceBase, SourceContext

class FolderPerLabel(NoiseSourceBase):
    name = "folders"

    @classmethod
    def from_config(cls, entry, ctx: SourceContext):        # entry = this YAML item; ctx.resolve_root reads `root`
        return cls(ctx.resolve_root(entry))

    def clips(self):                                       # metadata only; path is relative to self.root
        for wav in sorted(self.root.glob("*/*.wav")):
            yield NoiseClip(clip_id=f"{wav.parent.name}/{wav.stem}", path=str(wav.relative_to(self.root)),
                            label=wav.parent.name, group_id=wav.parent.name)
```

```yaml
pool:
  sources:
    - {use: ./my_noise.py:FolderPerLabel, root: noise/folders}
```

`fetch()` (used by `autosqa datagen noise fetch`) and `external_files()` (metadata files the catalog should
fingerprint, e.g. your CSV) are optional; a line appended to `self.notes` during `clips()` (how many clips a
filter of yours dropped) is printed in the catalog's summary block. Several sources can be combined in one run;
give each a unique `name`.

### A split strategy (`split.use`)

Called once with every catalog clip; returns `{clip_id: "train" | "val" | "test"}`. Extra keys of the `split:`
section arrive as keyword arguments. Hold out one label entirely:

```python
from autosqa.core.ids import SPLITS, stable_bucket

class HoldoutLabel:
    def assign(self, clips, *, ratios, seed, holdout):
        return {c.clip_id: ("test" if c.label == holdout else SPLITS[stable_bucket(c.clip_id, ratios, seed)])
                for c in clips}
```

```yaml
split: {use: ./my_noise.py:HoldoutLabel, ratios: [0.8, 0.1, 0.1], seed: 42, holdout: siren}
```

### A sampler (`sampling.use`)

Receives `pools[split][label]` (noise clips per canonical label) and `demand[split]` (speech clips that get noise)
and returns one `PlanRow` per speech clip. Draw uniformly, cycling through the pool:

```python
import itertools
from autosqa.datagen.noise_prep.types import PlanRow

class RoundRobin:
    def plan(self, pools, demand, *, rng):
        rows = []
        for split, speech in demand.items():
            clips = sorted(c.clip_id for label in pools[split] for c in pools[split][label])
            rng.shuffle(clips)
            for sc, cid in zip(sorted(speech, key=lambda s: s.sample_id), itertools.cycle(clips)):
                rows.append(PlanRow(sc.sample_id, split, cid))
        return rows
```

```yaml
plan:
  sampling: {use: ./my_noise.py:RoundRobin, seed: 42, exclude: null, corpus_codes: [MYCORPUS]}
```

`rng` is `random.Random(sampling.seed)`; extra keys of `sampling:` are passed as keyword arguments. A sampler may
also offer `predict(pool_sizes, n_samples, **params) -> {label: expected events}` for `--dry-run`.

### A label space (`label_space.use`)

A label space says what a label string *is*: `canon(s)` (canonical spelling or `None`), `labels()`, `category(label)`
and `relation(a, b)`. The plan pools clips by `canon(label)`, so the space decides which clips count as the same
class; the same object later formats targets and scores predictions (an event dimension names the same
declaration, see [dimensions.md](dimensions.md)). A registered label space is a *factory*
`(cfg, *, base_dir, catalog_labels)` -- `cfg` is the declaration minus `use`, `base_dir` the directory its paths are
relative to, `catalog_labels` the distinct labels of the catalog -- that declares `file_keys`, the keys of its
declaration that name files, so the plan can fingerprint them without knowing what they mean (the built-ins:
`flat.file_keys == ("table",)` and `audioset_leaves.file_keys == ("table",)`):

```python
from autosqa.dimensions.label_space import FlatLabelSpace

def prefix_space(cfg, *, base_dir, catalog_labels):
    """Labels 'dog/bark' and 'dog/howl' are one class 'dog'."""
    heads = sorted({label.split("/")[0] for label in catalog_labels})
    return FlatLabelSpace((h, None, "|".join(l for l in catalog_labels if l.split("/")[0] == h)) for h in heads)

prefix_space.file_keys = ()          # reads no file; a factory without file_keys is refused
```

```yaml
plan:
  label_space: {use: ./my_noise.py:prefix_space}
```

`relation(a, b)` returns one of five words, and every consumer (the type metric of an event dimension, a
report) understands exactly these:

| Relation | Meaning |
|---|---|
| `exact` | `canon(a) == canon(b)` |
| `ancestor` | `a` lies above `b` in the space's hierarchy (`a` = "Dog", `b` = "Bark") |
| `descendant` | `a` lies below `b` |
| `unrelated` | both are known, neither contains the other |
| `unknown` | at least one of the two is not in the space (`canon` returned `None`) |

The built-in spaces (`flat`, `audioset_leaves`) only ever answer `exact`, `unrelated` or `unknown`; `ancestor` /
`descendant` are for a space of your own that has a hierarchy.

## 3. YAML reference (`noise_prep:` section)

The section has one subtree per step -- `pool` (catalog), `split`, `plan` -- so that editing, say, the sampling
seed makes only the plan stale, never the probed catalog.

| Key | Required | Meaning |
|---|---|---|
| `pool.sources` | yes | List of source entries. Each has `use` (registry spec) and `root` (directory; relative to the run directory or absolute; `${VAR}` is expanded when used, so `root: ${NOISE_ROOT}/FSD50K` follows a copy staged per job without making anything stale). Built-ins: `csv_dir` (`table`, optional `columns`, optional `name`); `fsd50k`, `esc50`, `urbansound8k` (AudioSet example; need the shared keys below). |
| `split.use` | yes | `random_by_clip` (stable hash of `clip_id`) or your class. |
| `split.ratios`, `split.seed` | yes | Three numbers (train, val, test) summing to at most 1; the hash seed. Further keys go to `assign()`. |
| `plan.label_space.use` | yes | `flat` (`table`: CSV `label[,category][,aliases]` with `\|`-separated aliases, or `null` = the catalog's labels), `audioset_leaves` (needs `table`), or your factory. Every key the factory lists in `file_keys` must be present (a path, or `null` where allowed). |
| `plan.sampling.use` | yes | `balanced_sqrt` (needs `sqrt_exponent`, `reuse_cap`) or your class; further keys go to `plan()`. |
| `plan.sampling.seed` | yes | Seed of the sampler's `random.Random`. |
| `plan.sampling.exclude` | yes (nullable) | CSV with a `clip_id` column of catalog clips to leave out, or `null`. Unknown ids and empty rows are errors. |
| `plan.sampling.corpus_codes` | yes | Exactly the codes under `corpora:` of `run.yaml`; their final manifests `manifests/<CODE>.json` must exist. The plan is frozen to that set. |
| `speech_split.ratios`, `speech_split.seed` (top level, next to `cells`) | yes | How speech clips are split; noise-train is only mixed into speech-train, etc. Read by `noise.plan` and `inject` through one function; a distortion-only run declares only this, no `noise_prep:` block |
| `pool.ontology`, `pool.label_map`, `pool.remove_branch_mids` | AudioSet sources only | Ontology JSON, ESC-50/UrbanSound8K native-label map, ontology nodes whose whole branch is dropped. |

Paths inside the section (`table`, `ontology`, `label_map`, `exclude`) are relative to the preset file the run was
initialised from; `root` is relative to the run directory. Every one of them may name an environment variable
(`${VAR}` / `$VAR`), expanded when the path is used and kept as written in `run.yaml` and in the fingerprint; an
unset variable is an error naming the key. Two further inputs come from outside the section:
`run.seed` and `cells` (`clean`, `noise_only`, `distortion_only`) decide, per speech clip, whether it receives noise --
exactly as the injection step will decide it. `cells` is therefore part of the plan's fingerprint: editing it makes
`noise.plan` STALE (and nothing else).

### Built-in `balanced_sqrt` in one paragraph

Within each split, the probability of drawing a label is proportional to `n_clips ** sqrt_exponent` (0.5 flattens
the long tail without going uniform). A noise clip is never assigned to more than `reuse_cap` speech clips (hard);
a label whose clips are all at the cap drops out of the draw. Inside a label, clips are drawn round-robin across its
sub-labels (`label_id`, or the label itself), so a merged label spreads its draws over all members. `--dry-run`
prints the expected events per label from the same formula the draw follows.

### Output records

| Step | Key | Fields |
|---|---|---|
| `noise.catalog` | `clip_id` | `source, file_path, duration, sample_rate, label, category, group_id, label_id, extra` (`file_path` is relative to the `root` of `source`, never absolute: the pool may move without touching a record, and the dataset's `src_path` never carries a machine path) |
| `noise.split` | `clip_id` | `split` |
| `noise.plan` | `sample_id` (`<CODE>:<file_id>`) | `speech_split, noise_clip_id, label` (canonical), `category, label_id` |

## 4. The AudioSet example

The shipped preset (`configs/presets/autosqa_1k.yaml`) uses FSD50K, ESC-50 and UrbanSound8K labelled with AudioSet
ontology nodes (`autosqa.datagen.noise_prep.audioset`):

* `pool.ontology` is the AudioSet ontology file, a path relative to the run directory (or absolute). It is **not**
  shipped with this package: `autosqa datagen noise fetch --run runs/x` downloads it from a pinned commit of
  https://github.com/audioset/ontology and checks its SHA-256, together with the three datasets
  (`huggingface_hub`; `pyarrow` for UrbanSound8K). A different file already at that path is refused.
  Downloads that Hugging Face throttles wait for the server's `Retry-After`. If clips still fail, the
  command stops, writes them to `<root>/fetch_failures.tsv`, and a re-run fetches only what is missing;
  `datagen noise catalog` refuses a pool with missing or unreadable files, listing them.
* `label_map` maps the ESC-50/UrbanSound8K class names to nodes; `remove_branch_mids: ["/m/09x0r"]` drops every
  clip carrying a Speech node.
* `plan.label_space: {use: audioset_leaves, table: ...}` makes the full display name of the labelled node the label
  (aliases such as "gunfire" for "Gunshot, gunfire" fold to it). It reads only its table
  (`configs/label_space/audioset_leaves.csv`: `label_id, label, category`), so scoring needs no ontology.
  `leaves_table_from_catalog` in the same module writes such a table from your own catalog.

**Licences and attribution.** The class names and ids come from the AudioSet Ontology (Gemmeke et al., "Audio Set:
An ontology and human-labeled dataset for audio events", ICASSP 2017; https://github.com/audioset/ontology), which
Google releases under CC BY-SA 4.0. `audioset_leaves.csv` lists node ids with their names and top-level names only;
if you publish a dataset built with it, credit the ontology the same way. The noise clips keep their own licences: FSD50K is CC BY 4.0
as a whole with per-clip licences (CC0 / CC BY 3.0 / CC BY-NC 3.0 / CC Sampling+ 1.0, listed in its `clips_info`
files); ESC-50 is CC BY-NC 3.0 as a whole (its ESC-10 subset CC BY 3.0); UrbanSound8K is CC BY-NC 3.0. Check them
before you release audio mixed from them.
