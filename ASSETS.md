# Third-party assets and their licences

The pipeline's code is MIT-licensed. The data and models it downloads or runs are not part of this repository and
keep their own licences. Several of them restrict commercial use, and some of those terms carry over to the data the
pipeline generates. This page lists what the shipped preset (`configs/presets/autosqa_1k.yaml`) and the optional
extras use. Check each licence yourself before you release generated data; this page is not legal advice.

## Speech corpora

| asset | used for | licence | source |
|---|---|---|---|
| LibriSpeech | English clean speech | CC BY 4.0 | https://www.openslr.org/12/ |
| Multilingual LibriSpeech | English, German, French, Spanish clean speech | CC BY 4.0 | https://www.openslr.org/94/ (fetched from `facebook/multilingual_librispeech` on Hugging Face) |

CC BY 4.0 requires credit and a note that the audio was modified. Clips that keep their original audio stay under
CC BY 4.0 whatever licence you choose for the rest. The Hugging Face MLS card asks users not to attempt to
determine the identity of the speakers (https://huggingface.co/datasets/facebook/multilingual_librispeech,
"Personal and Sensitive Information").

## Noise pool

| asset | licence | source |
|---|---|---|
| FSD50K | CC BY 4.0 as a dataset; **each clip has its own Freesound licence**: CC0, CC BY 3.0, CC BY-NC 3.0 or CC Sampling+ 1.0 | https://zenodo.org/records/4060432 (fetched from `Fhrozen/FSD50k`) |
| ESC-50 | CC BY-NC 3.0 as a dataset (the ESC-10 subset CC BY 3.0); each clip's Freesound licence is listed in its LICENSE file | https://github.com/karolpiczak/ESC-50 |
| UrbanSound8K | CC BY-NC 3.0 for the whole dataset per the authors' site; the Zenodo record (https://zenodo.org/records/1203745) lists CC BY-NC 4.0. There are no per-clip licences | https://urbansounddataset.weebly.com/urbansound8k.html (fetched from `danavery/urbansound8K`) |
| AudioSet ontology | CC BY-SA 4.0 | https://github.com/audioset/ontology (`datagen noise fetch` downloads a pinned commit) |

`datagen noise fetch` downloads FSD50K and UrbanSound8K from the community copies named above, not from Zenodo, and
every source at a fixed commit (`revision` in `autosqa/datagen/noise_prep/audioset/sources.py`; override it with a
`revision:` key on the source entry).

A noise clip mixed into speech travels with the resulting file. The consequences for each licence:

- **CC0** carries no obligation.
- **CC BY** requires per-clip credit; `inject` records the source and clip id of every noise event (`noise_clip_id`), so credit can be traced.
- **CC BY-NC** makes that file non-commercial.
- **CC Sampling+ 1.0** is retired and compatible with no other CC licence. Exclude it if you need a clean licence.

The ontology is used only for class names and ids. That is a collection, not an adaptation, so the ShareAlike term
does not reach the audio or the labels. A published class table that copies or reshapes the hierarchy may be an
adaptation and then needs its own CC BY-SA notice; this repository's `configs/label_space/audioset_leaves.csv`
carries one in `NOTICE`.

## Labelers

| model | used for | licence | source |
|---|---|---|---|
| NISQA, NISQA-TTS | overall quality, noisiness, discontinuity, coloration, loudness; naturalness | code MIT, **weights CC BY-NC-SA 4.0** | https://github.com/gabrielmittag/NISQA (clone it to `third_party/NISQA`) |
| STOI (`pystoi`) | intelligibility | MIT | https://github.com/mpariente/pystoi |
| DistillMOS (`distillmos`) | clean-speech gate | MIT | https://pypi.org/project/distillmos/ |
| DNSMOS (`speechmos`) | clean-speech ranking | MIT | https://github.com/microsoft/DNS-Challenge (via `speechmos`) |

The NISQA README licenses the weights and says nothing about the scores they produce. Whether scores inherit
NC-SA is open. The cautious choice is to release the labels under CC BY-NC-SA 4.0, as AutoSQA-1k does.

## Language models

| model | used for | licence | source |
|---|---|---|---|
| Qwen3.5-9B | descriptions (`describe generate`, vLLM backend) | Apache-2.0 | https://huggingface.co/Qwen/Qwen3.5-9B |
| DeepSeek API (`deepseek-v4-pro`) | seed descriptions for the few-shot examples (`describe seed`) | DeepSeek Open Platform terms: outputs belong to the user; disclose that content is AI-generated | https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html |
| Qwen2.5-Omni-3B | base model of the training examples (`examples/train/`) | **Qwen Research License** (non-commercial); a released fine-tune must include the licence, a NOTICE and "Built with Qwen" | https://huggingface.co/Qwen/Qwen2.5-Omni-3B |

## Libraries

The distortions are synthesised by the pipeline's own code with audiomentations (MIT), pyroomacoustics (MIT),
librosa (ISC), pyworld (MIT), torchaudio and soundfile (BSD) and python-soxr (LGPL-2.1+, used as an unmodified pip
dependency). These licences govern redistribution of the libraries, not of the audio they produce.

## What this means for a generated dataset

With the shipped preset, the noise and the NISQA labels set the licence ceiling:

- **Audio.** A clip mixed with CC BY-NC noise is non-commercial. A clip with CC BY noise needs that clip's credit.
- **Labels.** The cautious reading of the NISQA weight licence makes the labels CC BY-NC-SA.

AutoSQA-1k (https://huggingface.co/datasets/Lorex-Labs/AutoSQA-1k) is released with a per-clip audio licence (the
speech licence plus the noise clip's own licence) and its labels, events and descriptions under CC BY-NC-SA 4.0.
Its hosted audio leaves out clips mixed with CC Sampling+ noise or whose noise licence could not be verified;
those clips keep their annotations (see the dataset's `excluded_audio_ids.csv`). For a commercially usable dataset you would need:

- noise only from CC0 / CC BY clips, which leaves out UrbanSound8K, the NC part of FSD50K and ESC-50, and Sampling+;
- labelers whose weights allow commercial use.
