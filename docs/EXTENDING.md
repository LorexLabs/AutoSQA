# Extending the pipeline

Every pluggable slot of the pipeline is a *registry*: a table from a short name to the Python object that
implements it. A configuration file names an implementation with one of three spellings, and your own
implementation needs no registration step -- you point the YAML at the file it lives in.

## The three spellings

Every `kind:` / `use:` / `source:` / `format:` / `backend:` / `formatter:` / `parser:` / `placement:` / `rule:`
value in a configuration file is resolved with `Registry.get(spec)`, which accepts exactly three forms:

| Spelling | Example | What happens |
|---|---|---|
| bare name | `nisqa` | Looked up in the table. **Never imports anything.** The defining module must already be imported (built-ins through `autosqa.builtins`, plugins through `--plugins`). Unknown names raise `RegistryError` listing the registered names and close matches. |
| dotted module | `mypkg.labelers:MyLabeler` | Imports `mypkg.labelers` from `sys.path` and returns the attribute (`Symbol.attr` chains are allowed). |
| file path | `./plugins/my_labeler.py:MyLabeler`, `/abs/path/x.py:Sym` | Imports the file under a unique module name derived from its absolute path, so the same file imported through any spelling is executed once and yields the same module. A relative path is relative to the preset (or the corpus file) it is written in: `autosqa run init` makes it absolute, so the run works from any directory; a path may name an environment variable (`${PLUGINS}/x.py:Sym`), expanded when the file is loaded. |

The `@register` decorators inside an imported module run as a side effect, so the dotted and path spellings
also make the module's bare names available afterwards. Registering a *different* object under an existing
name raises `RegistryError`; registering the same object again is a no-op, so re-importing a module is harmless.

## Plug-in files are fingerprinted

Every `./file.py:Symbol` string inside a step's fingerprinted configuration sections -- a distortion, a
placement, a labeler, an LLM backend, a noise or corpus source, a selection rule, a table parser -- is an external
file of that step (`external_files` entry `plugin:<spec>`), whatever the key is called. Editing the file makes
exactly the steps that read it STALE (`autosqa run status` names the file); a step never has to declare its own
plug-ins. Model files named by configuration are external files too (`labelers.nisqa.weights`); a Hub model is
not a file, so pin `revision` for `hf_audio_classifier` (the summary prints the commit hash that was loaded).
`autosqa run init` rewrites relative plug-in paths to absolute ones, so a run continued from another working
directory still finds them.

## Plugin loading

`autosqa --plugins P [P ...]` calls `load_plugins(paths)` before dispatching a command. Each entry is, in order
of precedence:

1. an existing **directory**: inserted at the front of `sys.path`; every top-level `*.py` file whose name does
   not start with `_` is imported under its own file name (so sibling plugins can import each other). File
   names must be valid identifiers; sub-directories are not scanned;
2. an existing **`.py` file**: imported by path;
3. otherwise a **dotted module name**, imported from `sys.path`.

A path that looks like a file or directory but does not exist is an error; so is a plugin file whose module
name is already taken by another module (for example a plugin called `json.py`).

## The extension points

One paragraph per registry; each guide shows a complete example you can copy.

**Corpus sources** (`CORPUS_SOURCES`, corpus file key `source`). A class with `scan()` yielding one `ClipRecord`
per clip and, when it knows where the audio comes from, `fetch()`; source-specific keys of the corpus file are
declared in `option_keys` / `required_options`. Tables the source ships (a speaker list) are declared in
`metadata_tables()` and go through the same gated join as `metadata_csv`. A source that builds its records
from metadata alone (durations known in advance) sets `needs_audio_root = False`: the corpus is then scanned,
scored and filtered before its audio exists, and its `fetch()` downloads only the selected clips.
See [corpus_and_filtering.md](corpus_and_filtering.md), section 2 (example file:
`examples/corpus_sources/clip_table.py`).

**Metadata table formats** (`METADATA_TABLES`, corpus file key `metadata_csv.format`). A function
`(path, key) -> {key_value: {column: value}}`; `csv` is built in, `librispeech_speakers` and `mls_metainfo`
are registered by the two corpus sources that ship those tables and can be used from any corpus file.
See [corpus_and_filtering.md](corpus_and_filtering.md), section 5.

**Selection rules** (`SELECT_RULES`, corpus file key `filtering.rules[].rule`). A function `(clips, **params)
-> clips` (parameters come from the YAML and are checked against the signature) or a `BaseRule` subclass that
reports its effective thresholds. See [corpus_and_filtering.md](corpus_and_filtering.md), section 3.

**Labelers** (`LABELERS`, `labelers.<id>.use`). An expert model as a resumable step: subclass `PerClipLabeler`
(one clip at a time, optionally in a process pool), `BulkLabeler` (a whole batch) or `Labeler` (your own
batching), declare `requires`, `provides` and `config_keys`. When the fields depend on the configuration
(one class, different field lists per instance), override the classmethod `provides_for(params)` instead of
setting `provides`; the preflight then checks the dimensions against each configured instance (example file:
`examples/labelers/level_stats.py`). A dimension reads a labeler's field through
`source: <labeler id>.<field>`; the `extract` step joins every labeler a dimension reads into one record per
clip. See [labelers.md](labelers.md) (example file: `examples/labelers/pesq_labeler.py`; for a Hugging Face
classifier no code is needed, only a `label_map`) and [dataset_records.md](dataset_records.md) for the records.

**Noise sources, splits, samplers** (`NOISE_SOURCES` / `NOISE_SPLITS` / `NOISE_SAMPLERS`, `noise_prep.pool.
sources[].use` / `noise_prep.split.use` / `noise_prep.plan.sampling.use`). Where labelled noise clips come from,
how they are assigned to train/val/test, and which noise clip each speech clip gets; each is ~20 lines of
Python satisfying a protocol in `autosqa.datagen.noise_prep.types`. See [noise_pool.md](noise_pool.md), section 2.

**Label spaces** (`LABEL_SPACES`, `label_space.use` in `noise_prep.plan` and in an event dimension's `params`).
A factory `(cfg, *, base_dir, catalog_labels)` returning an object with `canon` / `labels` / `category` /
`relation`; it declares `file_keys`, the keys of its declaration that name files, so the pipeline can
fingerprint them without knowing the space. See [noise_pool.md](noise_pool.md), section 2, and
[dimensions.md](dimensions.md) for where a dimension names one.

**Dimension kinds, target formatters, event parsers** (`KINDS`, `FORMATTERS`, `EVENT_PARSERS`; dimension
keys `kind`, `params.target.formatter`, `eval.parser`). What a value *is*, how its training target is printed
and how a model's answer is parsed back. See [dimensions.md](dimensions.md), "Add a kind or a formatter". An
event parser is any object with `parse_line(line) -> (type, start, end, label) | None`; name it in a dimension's
`eval.parser` to read answers written in another frame than the dimension's own `target.line`
([evaluation.md](evaluation.md)). A plug-in kind is evaluated when it subclasses one of the built-in kinds.

**Distortions and placements** (`DISTORTIONS` / `PLACEMENTS`, `distortion.subtypes[].use` / `noise.placement.use`).
What is done to a span of a clip, and where a noise clip goes. A distortion subclasses `Distortion`: a `name`
(the label written into the data), a default `span`, a `defaults` mapping of its YAML parameters and
`apply(seg, ctx) -> (samples, params)`; a placement is any class with `place(speech_dur, noise, sr, rng) -> Span`.
See [injection.md](injection.md) (example files: `examples/distortions/telephone_band.py`,
`examples/placements/start_of_clip.py`).

**LLM backends** (`LLM_BACKENDS`, `describe.backend.use` / `describe.seed.backend.use`). How the describer model is
reached: subclass `LLMBackend`, list the parameters you accept in `defaults`, load the model in `setup()` and
implement `generate(requests)` yielding `(id, text)` — or `(id, self.failure(reason))` for a request that failed
for good, which is counted and gated by `max_error_rate`. `vllm`, `transformers` and `openai_compat` are built
in. The prompt texts, the `[Data]` template and the few-shot examples are plain files named in `run.yaml`, so
changing what the model is told needs no code at all. See [descriptions.md](descriptions.md) (example file:
`examples/llm_backends/echo_backend.py`).

## Gates are not fingerprinted

A step's fingerprint covers everything that changes a record: its configuration sections, its inputs, its
external files and `impl_version`. A *gate* only decides whether the step may complete -- `labelers.<id>.max_error_rate`,
`noise.max_unplaceable`, `data.max_missing`, `describe.seed|generate|regenerate.max_error_rate`,
`describe.collect.max_dropped`, `corpora.<CODE>.metadata_csv.max_missing` -- so it is listed in the step's
`gate_keys`, left out of the fingerprint and recorded in the sidecar under `gates` (limit, package default and
the value measured when the step completed). Editing a gate therefore never makes a step stale; instead the gate
is re-evaluated against the current `run.yaml` every time the step runs, including the "already complete" fast
path: lower a gate below what a complete step measured and the next run stops with a `GateError`, and
`autosqa run verify` reports it. To accept a failure share after the fact, raise the gate in `run.yaml`; the
step completes on the next run and nothing downstream is discarded. A step of your own declares a gate with
`gate_keys = ("my.section.max_failed",)`, `gate_defaults = {...: 0.0}` and `self.gate_measured[key] = share` in
`finalize()` (see `autosqa/core/step.py`).

## Fingerprinting part of a file

A step that depends on only part of a file returns a `FileView` from `external_files()` instead of the path:

```python
from autosqa.core.rundir import FileView

def external_files(self):
    return {"dimensions": FileView(self.dimensions_path, "autosqa.dimensions.views:datagen_view")}
```

The view is a function `path -> JSON-serialisable object` (a `FILE_VIEWS` registry spec; write it as
`pkg.mod:function` so that `autosqa run status` can import it in any process). The step is fingerprinted by the
hash of what the function returns, so an edit outside that part -- a comment, a question only the training rows
read -- makes nothing STALE. The sidecar records the view next to the file. The dimensions file is read this way:
`extract`, the `describe` steps and `dataset` through `datagen_view`, `data.stage1` / `data.stage2` through
`training_view_stage1` / `training_view_stage2` ([dimensions.md](dimensions.md), "Which edits recompute what").
A view also carries the checksum of every plug-in file the part it covers names (a `./file.py` kind or target
formatter), so an edited plug-in makes exactly the steps that run it STALE.

`autosqa run status` recomputes the views, so it resolves the kinds and formatters of the dimensions file:
run status needs the same `--plugins` as the run (and, for a `./file.py` spec in the dimensions file, the same
working directory); without them it reports every step that reads the file as STALE with "cannot be resolved".

## What a plugin must not do

An implementation may not skip data silently: a record it cannot handle is an error listing the ids (or, for a
labeler, a declared per-clip failure that is counted, printed and gated). It may not read a file the pipeline
does not know about: declare it (`external_files()`, `file_keys`, `metadata_tables()`) so that an edit makes
the step STALE instead of quietly changing the output.
