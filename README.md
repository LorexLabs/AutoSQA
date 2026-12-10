# AutoSQA

Developed by [Yijie Li](https://github.com/chaos0732) as his master's thesis at Lorex Labs.

A pipeline for building and evaluating descriptive speech-quality datasets. It takes clean speech and a labelled
noise pool, injects controlled degradations, labels every clip with expert quality models, has an LLM write a
natural-language description of each clip, exports chat-format training rows for an audio language model, and scores
the trained model.

The pipeline built **AutoSQA-1k**, a 1,000-hour dataset in English, German, French and Spanish. Every clip carries:

- seven quality ratings;
- speaker gender;
- time-stamped noise and distortion events;
- a description.

- Paper: [Towards Scalable Speech Quality Assessment with Natural Language Reasoning and Descriptions](https://arxiv.org/abs/2612.12166) (arXiv:2612.12166)
- Dataset: [Lorex-Labs/AutoSQA-1k](https://huggingface.co/datasets/Lorex-Labs/AutoSQA-1k)
- Model: [Lorex-Labs/AutoSQA-1k-Qwen2.5-Omni-3B-LoRA](https://huggingface.co/Lorex-Labs/AutoSQA-1k-Qwen2.5-Omni-3B-LoRA), a LoRA adapter for Qwen2.5-Omni-3B trained on AutoSQA-1k

**Licences of what you build.** The code is MIT, but the data it makes is not automatically free to use. With the
default recipe the audio carries non-commercial terms (ESC-50 and UrbanSound8K are CC BY-NC, some FSD50K clips CC
BY-NC or CC Sampling+), and the quality labels come from NISQA weights licensed CC BY-NC-SA 4.0. Check
[ASSETS.md](ASSETS.md) before you publish or use generated data commercially.

## What it does

| # | stage | commands | what happens |
|---|---|---|---|
| 1 | clean speech | `datagen corpus scan` | list every clip of each speech corpus |
| 2 | filtering | `datagen label run --on clean`, `datagen filter select`, `datagen corpus fetch` | score the clean clips, keep the best by a rule chain, download any missing audio |
| 3 | noise pool | `datagen noise` | fetch the noise sources, catalog and split them, plan which noise clip each speech clip gets |
| 4 | degradation | `datagen inject` | mix noise at a sampled SNR, apply distortions, record every event with its time span |
| 5 | SQA labels | `datagen label run / extract / qc` | score the degraded audio with expert models (NISQA, NISQA-TTS, STOI) and check the score distributions |
| 6 | descriptions | `datagen describe`, `datagen dataset` | an LLM writes one paragraph per clip from its labels; `dataset` joins labels and descriptions into the final records |
| 7 | training rows | `data build`, `data export` | chat rows for the two training stages, exported for ms-swift |
| 8 | training | [examples/train/](examples/train/README.md) | LoRA fine-tuning of Qwen2.5-Omni-3B with ms-swift (shell scripts) |
| 9 | evaluation | `eval` | score the model in-domain, on other datasets' human ratings, and for description faithfulness |

`datagen report` writes statistics, figures and a datasheet for a finished dataset. What each clip is labelled with
(stages 5-9) is declared in one *dimensions* file, `configs/dimensions/autosqa_1k.yaml`.

Every step writes to a run directory, records what it read, and can be resumed. `autosqa run status` shows which
steps are STALE after a configuration change, and `autosqa run verify` re-checks the written files against their
checksums.

The design rules are:

- **Declared, not hard-coded.** What a clip is labelled with is declared in a *dimensions* file (`configs/dimensions/`).
  That file drives the training targets, the description prompts, the extraction schema and the evaluation, so adding
  a quality dimension is a YAML edit.
- **Pluggable.** Corpus sources, noise sources, labelers, distortions, placements, selection rules, LLM backends,
  label spaces, dimension kinds and answer parsers are registries; your own implementation is a Python file named in
  the configuration ([docs/EXTENDING.md](docs/EXTENDING.md)).
- **Fail loud.** Missing or broken data stops a step with the offending ids; nothing is skipped or defaulted silently.

## Install

Python 3.12 or 3.13. The core needs only `numpy`, `PyYAML`, `soundfile` and `soxr`; each stage's heavy
dependencies are optional extras. To build a dataset with the shipped preset:

```bash
git clone https://github.com/LorexLabs/AutoSQA && cd AutoSQA
pip install -e '.[datagen,nisqa,hf,vllm,report]'
git clone https://github.com/gabrielmittag/NISQA third_party/NISQA   # NISQA is not a pip package; weights included
```

| extra | for |
|---|---|
| `datagen` | audio synthesis, resampling and the signal-based labelers (torch, librosa, DistillMOS, DNSMOS, STOI) |
| `nisqa` | what the NISQA checkout imports on top of `datagen` |
| `hf` | downloading the noise sources from Hugging Face; Hugging Face labelers; the transformers LLM backend |
| `vllm` | fast description generation |
| `report` | figures of the dataset report |
| `swift` | the training examples (ms-swift) |

`pip install -e .` alone is enough to build training rows from existing records and to run `autosqa eval`.

## Before a run

There are two starting points:

- **Your own speech and noise:** the starter project in `configs/examples/`. Copy it to
  `configs/<your_project>/` and edit the lines marked (1)-(7) and (a)-(b); the comments in its files walk
  through every choice. You need a folder of clean speech with the speaker in the folder or file name, a table
  of each speaker's gender, and a folder of noise recordings with a CSV `clip_id,path,label`. If your
  noise files are named after their class (`AirConditioner_3.wav`), this writes the CSV:

  ```bash
  cd /path/to/my_noise && python -c "import csv,pathlib; w=csv.writer(open('clips.csv','w',newline='')); w.writerow(['clip_id','path','label']); [w.writerow([f.stem, f.name, f.stem.rsplit('_',1)[0]]) for f in sorted(pathlib.Path('.').glob('*.wav'))]"
  ```

- **The AutoSQA-1k recipe:** `configs/presets/autosqa_1k.yaml` with LibriSpeech, Multilingual LibriSpeech and the
  AutoSQA-1k noise collections, as described below.

**Speech data (AutoSQA-1k recipe).** Download the corpora you use into one directory and point `AUTOSQA_DATA` at
it. The shipped corpus files (`configs/corpora/`) expect:

| corpus file | folder under `$AUTOSQA_DATA` | where to get it |
|---|---|---|
| `LS.yaml` | `librispeech/LibriSpeech` (all seven subsets, `SPEAKERS.TXT`) | https://www.openslr.org/12/ |
| `MLSEN.yaml`, `MLSDE.yaml`, `MLSES.yaml`, `MLSFR.yaml` | `mls_english`, `mls_german`, `mls_spanish`, `mls_french` (official layout with `metainfo.txt`; for English the FLAC release) | https://www.openslr.org/94/ |

```bash
export AUTOSQA_DATA=/path/to/speech_corpora
```

A corpus file you do not need can simply be left out of the preset's `corpora:` list.

**Noise (AutoSQA-1k recipe).** `autosqa datagen noise fetch` downloads FSD50K, ESC-50, UrbanSound8K and the
AudioSet ontology into the run directory; nothing to prepare.

**Hardware.** DistillMOS, DNSMOS and NISQA run on a GPU or, slowly, on the CPU. Description generation with
vLLM needs a GPU that holds Qwen3.5-9B (or point `describe.backend` at any OpenAI-compatible endpoint). Settings
marked `(machine)` in the preset (workers, batch sizes, GPU memory) only change speed; size them to your machine.

**Few-shot examples.** The AutoSQA-1k preset seeds candidate descriptions with the DeepSeek API (`export
DEEPSEEK_API_KEY=...`) and lets you pick four examples; the starter project reuses the AutoSQA-1k examples by
default. To reuse them with the AutoSQA-1k preset too, skip `describe seed` and `describe fewshot` and set in your
`run.yaml`:

```yaml
describe:
  examples: {use_step: false, file: <repo>/configs/prompts/fewshot_examples.json}
```

## Quick start

A run starts from a *preset*. `configs/presets/autosqa_1k.yaml` uses the corpora, noise sources, distortions,
labelers, dimensions and language models of AutoSQA-1k. `run init` copies it into the run directory; every later step reads only
that copy.

```bash
autosqa run init --preset autosqa_1k --run runs/my_run       # writes runs/my_run/run.yaml

# 1-2. clean speech and filtering
autosqa datagen corpus scan    --run runs/my_run
autosqa datagen label run      --run runs/my_run --on clean   # the quality scores the selection rules rank by
autosqa datagen filter select  --run runs/my_run
autosqa datagen corpus fetch   --run runs/my_run              # download missing audio of the selected clips, verify all
autosqa datagen corpus check   --run runs/my_run              # optional preflight: can every label be produced?

# 3. noise pool
autosqa datagen noise fetch    --run runs/my_run
autosqa datagen noise catalog  --run runs/my_run
autosqa datagen noise split    --run runs/my_run
autosqa datagen noise plan     --run runs/my_run

# 4. degradation
autosqa datagen inject run     --run runs/my_run
autosqa datagen inject verify  --run runs/my_run

# 5. SQA labels
autosqa datagen label run      --run runs/my_run
autosqa datagen label extract  --run runs/my_run
autosqa datagen label qc       --run runs/my_run

# 6. descriptions
autosqa datagen describe seed    --run runs/my_run           # zero-shot candidates (skip both lines to reuse the
autosqa datagen describe fewshot --run runs/my_run           #   AutoSQA-1k examples, see "Before a run")
#   read runs/my_run/steps/describe.fewshot/candidates.md, then choose four:
#   autosqa datagen describe fewshot --run runs/my_run --pick <id>,<id>,<id>,<id> --use
autosqa datagen describe prompts  --run runs/my_run
autosqa datagen describe generate --run runs/my_run
autosqa datagen describe collect  --run runs/my_run          # if it drops clips: describe regenerate, then collect
autosqa datagen dataset           --run runs/my_run          # final records: labels + descriptions

# 7. training rows (8. training: examples/train/; 9. evaluation: autosqa eval)
autosqa data build             --run runs/my_run
autosqa data export            --run runs/my_run              # -> runs/my_run/export/

autosqa datagen report         --run runs/my_run              # statistics, figures, datasheet
```

Each command prints a summary and exits non-zero on a problem it cannot resolve; `autosqa run status
runs/my_run` shows where a run stands. Heavy steps (`inject run`, `label run`, `describe generate`) take
`--workers`, `--device` or `--shard` options.

**Your own data.** Run the same commands with `--preset configs/<your_project>/my_preset.yaml` (see
[Before a run](#before-a-run)). If a check stops a stage, its message names the setting to change; settings that
depend on dataset size are commented in the starter preset. Every component (corpus and noise
sources, labelers, distortions, LLM backends, selection rules) can be replaced by a Python file named in the
configuration: see [docs/EXTENDING.md](docs/EXTENDING.md) and [examples/](examples/).

## Documentation

The pages follow the pipeline; each starts with a short how-to and ends with a reference and a table of failure
messages.

| stage | page | topic |
|---|---|---|
| 1-2 | [corpus_and_filtering.md](docs/corpus_and_filtering.md) | clean speech corpora and the selection rules |
| 3 | [noise_pool.md](docs/noise_pool.md) | the noise pool: sources, split, sampling plan, label spaces |
| 4 | [injection.md](docs/injection.md) | mixing noise and applying distortions |
| 5 | [labelers.md](docs/labelers.md) | expert models that score every clip; label checks |
| 6 | [descriptions.md](docs/descriptions.md) | LLM descriptions: prompts, few-shot examples, backends, checks |
| 7-8 | [training_data.md](docs/training_data.md) | training rows, their export, and training with ms-swift |
| 9 | [evaluation.md](docs/evaluation.md) | scoring a trained model |
| | [dimensions.md](docs/dimensions.md) | the dimensions file: what each clip is labelled with (stages 5-9) |
| | [dataset_records.md](docs/dataset_records.md) | reference: what one clip's records look like at every step |
| | [dataset_report.md](docs/dataset_report.md) | statistics, figures and a datasheet for a finished dataset |
| | [EXTENDING.md](docs/EXTENDING.md) | plugging in your own sources, labelers, distortions, backends, kinds |
| | [ASSETS.md](ASSETS.md) | licences of the models and data the pipeline downloads |

## Paper and dataset

AutoSQA-1k was built with this pipeline. `configs/presets/autosqa_1k.yaml` uses its corpora, noise sources,
distortions, labelers, dimensions and language models; the settings of the released data are documented on the
[dataset card](https://huggingface.co/datasets/Lorex-Labs/AutoSQA-1k). `autosqa eval` scores a model on the
AutoSQA-1k test set and on other datasets as in the paper ([docs/evaluation.md](docs/evaluation.md)).

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)), copyright Lorex Labs AB. A few data files in this
repository (the AutoSQA-1k few-shot examples, AudioSet class names) carry their own licences; see [NOTICE](NOTICE). The
models and datasets the pipeline downloads keep their own licences, several of them non-commercial; see
[ASSETS.md](ASSETS.md) before using generated data.

## Citation

```bibtex
@misc{li2026autosqa,
  title         = {Towards Scalable Speech Quality Assessment with Natural Language Reasoning and Descriptions},
  author        = {Li, Yijie and Liang, Xinyu and Grau Jurado, Pol and Cumlin, Fredrik and Ottersten, Christoffer
                   and Ungureanu, Victor and Sch{\"u}ldt, Christian and Chatterjee, Saikat},
  year          = {2026},
  eprint        = {2612.12166},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  url           = {https://arxiv.org/abs/2612.12166}
}
```
