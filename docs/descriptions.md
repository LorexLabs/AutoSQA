# Descriptions: an LLM writes one paragraph per clip

After labeling, every clip has numbers and events (`steps/extract`). The description stage hands those to a
text LLM (the *describer*) and gets back one paragraph of prose per clip: "The speech is fair; a dog bark
between 6.3 and 10.3 seconds is intrusive ...". That paragraph becomes the stage-2 training target. Everything
the describer is told lives in three small text files and a JSON file of worked examples, and the model that
writes is one YAML mapping. You never edit pipeline code to change any of them.

```
autosqa datagen describe prompts  --run runs/x     # render + persist the prompt of every clip
autosqa datagen describe generate --run runs/x     # the model writes (GPU or API); raw answers are kept
autosqa datagen describe collect  --run runs/x     # clean, repair run-ons, validate; every drop is listed
autosqa datagen dataset           --run runs/x     # extract + description -> steps/dataset/records.jsonl
autosqa datagen describe audit    --run runs/x     # re-check the final records; exit status 1 on any hit
```

## Make it yours: four things you can change without reading any code

**1. Change the describer's instructions.** Copy `configs/prompts/describe_system.txt`, edit the copy, point
the run at it:

```yaml
describe:
  prompts:
    system: ./my_prompts/system.txt        # relative to your preset file
```

If the text contains `{scales}`, that placeholder is replaced by a numbered list of the `scale` sentences of
your dimensions, in declaration order, so the instructions never go out of date when you add a dimension. It is
optional: the shipped file spells its scales out by hand. `describe.prompts.task` is the second text (what to
write: length, style, "no numbers"); it is appended after the clip's data.

**2. Change what the model is told about a clip.** Edit a copy of `configs/prompts/describe_data.txt`:

```
[Data]
Background noise: {noise}, Loudness: {loudness}, PESQ: {pesq}, Overall quality: {overall}.
Events (time-stamped noise / distortion):
{events}
```

Placeholders are the **names of your dimensions** plus `{events}` (one line per event, printed with each event
dimension's `describe.line`). A dimension you do not mention is not shown to the model; a placeholder that names
no dimension is an error before anything runs.

**3. Use another model or endpoint: three YAML lines.**

```yaml
describe:
  backend: {use: vllm, model: mistralai/Mistral-7B-Instruct-v0.3, max_new_tokens: 512}
# or any OpenAI-compatible server (the key is read from the environment variable you NAME, never from a file):
  backend: {use: openai_compat, base_url: "http://localhost:8000/v1", model: my-model, api_key_env: MY_LLM_KEY}
# or plain transformers on a machine without vLLM:
  backend: {use: transformers, model: Qwen/Qwen2.5-7B-Instruct, batch_size: 8}
```

**4. Bring your own backend class.** This file is complete
([`examples/llm_backends/echo_backend.py`](../examples/llm_backends/echo_backend.py); it answers every prompt with a
canned text, which is also how you try the whole stage without a GPU):

```python
from autosqa.datagen.describe.backends.base import LLMBackend

class EchoBackend(LLMBackend):
    defaults = {"text": "<a paragraph of thirty-odd words>", "replies": {}, "fail": [], "truncate": []}

    def generate(self, requests):                       # requests: ChatRequest(id, system, user)
        for request in requests:                        # yield (id, text, finish_reason)
            if request.id in self.params["fail"]:
                yield request.id, self.failure("the echo backend was told to fail this clip"), None
            else:
                finish = "length" if request.id in self.params["truncate"] else "stop"
                yield request.id, self.params["replies"].get(request.id, self.params["text"]), finish
```

```yaml
describe:
  backend: {use: ./examples/llm_backends/echo_backend.py:EchoBackend}   # the default text is long enough to be kept
```

Followed literally, this ends with every description kept: the shipped default text has more than the 25 words
`describe.collect.min_words` asks for. A one-line `text: "A quiet recording."` would be dropped as `too_short` by
`describe collect` (exit 1) -- either give a real paragraph or set `collect: {min_words: 0}` for the dry run.

`defaults` lists the parameters you accept (use `REQUIRED` from the same module for a mandatory one); an unknown
YAML key is an error that lists the accepted ones. Load the model in `setup()`, release it in `close()`. Yield
`(id, text, finish_reason)` for every request in any order — `finish_reason` is `"stop"`, `"length"` (the answer hit
the token limit; `collect` drops it as `truncated`, so report it), another value the API gives, or `None`; for a
request that failed for good yield `(id, self.failure(reason), None)` — it is counted and gated, never skipped
silently. Anything you raise aborts the run.
A backend given as a file (`./my_backend.py:Cls`) is fingerprinted by the steps that call it (`describe.seed`,
`describe.generate`, `describe.regenerate`): editing it makes them STALE (the path is relative to the preset;
`run init` makes it absolute).

## The steps, in order

Each step is resumable and refuses to run on stale inputs (see `autosqa run status`). `--fresh` discards a
stale step together with everything computed from it.

| Command | Reads | Writes |
|---|---|---|
| `describe seed` | `extract` | `steps/describe.seed/records.jsonl`: zero-shot descriptions of a small stratified sample |
| `describe fewshot [--pick a,b,c,d] [--use]` | `describe.seed` | `candidates.md` (a shortlist for you to read) and, once you picked, `fewshot_examples.json` |
| `describe prompts` | `extract` + the four prompt files | one record per clip: `id, system, user, example_ids, skip` |
| `describe generate [--shard i/n] [--device D]` | `describe.prompts` | `id, raw, error, skip, finish_reason` — the model's text untouched |
| `describe collect` | `describe.generate`, `extract` | `id, description\|null, status, reasons[], source` + `collect_report.json` |
| `describe regenerate` (optional) | the clips `collect` dropped | the same record shape, `source: regenerate` |
| `dataset` | `extract`, `describe.collect` (+ `describe.regenerate`) | the final record: the extract record + the description |
| `describe audit` (a check, not a step) | `dataset` | `reports/describe_audit.json`, a printed block, exit status |

Prompts are always persisted, so "what did the model see for clip X" is
`grep X runs/x/steps/describe.prompts/records.jsonl`. `generate` keeps the raw answer and `collect` does all the
cleaning, so you can tighten a check and re-run `collect` without paying for generation again.

A run whose dimensions declare **no** stage-2 text dimension has nothing to describe: the `describe` commands
say so and stop, and `dataset` is a copy of `extract`.

### Picking the few-shot examples (`seed` → `fewshot`)

Worked examples make the describer's output far more uniform. They are picked by a person from seeds written
by a model **without** examples:

1. `describe seed` draws `per_cell` clips from each cell (`clean`, `noise_only`, `distortion_only`,
   `noise_and_distortion`), so that every kind of clip gets an example. Candidates are **all** clips of
   `extract`, whatever their speech split (restrict with `splits: [train]`). With `spread_by: overall` the draw
   inside a cell goes round-robin over the rounded value of that scalar dimension, so a cell is not represented by
   its most common quality level alone. The generator is `random.Random(run.seed)`; the same run draws the same clips.
2. `describe fewshot` discards seeds that are empty, have several paragraphs, fall outside
   `min_words`..`max_words`, or leak a number or metric name, and ranks the rest: share of dimensions whose
   `probe` matches + share of the clip's events whose time span the text states − 0.5 per stated span that
   matches no event − 0.002 per word away from `target_words`. No model judges anything. Read
   `steps/describe.fewshot/candidates.md`.
3. `autosqa datagen describe fewshot --run runs/x --pick <id>,<id>,<id>,<id> --use` writes your choice into
   `run.yaml` (`describe.fewshot.pick`), writes `fewshot_examples.json` and, with `--use`, sets
   `describe.examples.use_step: true` (and `file: null`): the prompt, collect and regenerate steps then read
   `describe.fewshot` as an input step, so a re-pick makes them stale through the graph and no path into the
   run directory is ever written to `run.yaml` (a copied or moved run keeps working). By default the pick must
   hold exactly one survivor of every cell (`one_per_cell: false` lifts that). Nothing is ever selected for you.

A `probe` is an optional key of a dimension: a regular expression that tells whether a text talks about it.

```yaml
- name: loudness
  probe: 'loud|volume|level|quiet|soft\b'
```

> **After you change the dimension set, re-seed and re-pick.** The examples talk about the dimensions that
> existed when they were written; the shipped `configs/prompts/fewshot_examples.json` belongs to the shipped
> dimensions and prompt texts.

`describe.examples.exclude_clips` decides what happens to a clip that *is* one of the examples (same id and
the same `[Data]` block). `false` (package default): it is described like every other clip, with its own answer
in its prompt. `true` (the preset): it is not sent to the model and keeps the example's description, which goes
through the same validation.

### What `collect` checks, and the run-on repair

A describer prompted with worked examples sometimes does not stop at the end of its turn: it writes a correct
description and then replays the prompt (`user`, `--- Example 1 ---`, `[Data] Background noise: 4.39 ...`).
The drift starts *before* the visible marker: the sentence in front of it is often copied from an example
(another example's event span). Delivering the examples as chat turns instead of one block was measured and is
**worse**, and with greedy decoding a re-run reproduces the same text. What works is a cut: `collect` walks the
sentences and truncates at the first one that contradicts the record —

* a **run-on marker**: a chat-role line, the few-shot frame, a header of your prompt files (`[Data]`), or a
  label of your `[Data]` template / a dimension name followed by a number (`Loudness: 4`). Generated from your
  template and dimensions, not a fixed list;
* a **stated time span** that matches none of the clip's events within `span_tolerance` (the union of two
  events that overlap or nearly touch counts as supported).

What is left must still be a description. Every record gets a `status`:

| status | meaning |
|---|---|
| `ok` | passed every check unchanged (apart from `<think>` stripping and whitespace) |
| `repaired` | something was cut (`reasons` says what) and the rest passed every check |
| `dropped` | no usable text; `description` is `null` and `reasons` says why |

| reason | what it means |
|---|---|
| `generation_failed` | the backend gave up on the request (see `max_error_rate`) |
| `truncated` | the backend reported `finish_reason: length` (the answer hit `max_new_tokens` / `max_tokens`); counted under `max_dropped`, retried by `describe regenerate` -- raise the token limit if it happens often |
| `empty`, `think_residue` | nothing left after cleaning; an unclosed `<think>` block (the model never answered) |
| `multi_paragraph`, `too_short`, `too_long` | shape and length (`single_paragraph`, `min_words`, `max_words`) |
| `truncated_too_short` | a repaired text below `repair_min_words`: a stub is worse than no description |
| `leak:<what>` | a number or metric name the model was told to paraphrase (below) |
| `runon`, `unsupported_span`, `example_span` | the two cuts above; `example_span` = the span is one of the examples' own events |

A refusal ("I'm sorry, I cannot ...") is not a reason of its own: such a text simply passes or fails the remaining
checks (length, leak, run-on marker, stated spans) like any other answer.

Every check is derived from the declared dimensions, the prompt texts or the clip's record — nothing is matched
against a list of previously seen failures; whether the prose semantically contradicts the record is measured by
the extraction-based faithfulness check of the evaluation stage, not by patterns.

**Leaks.** Event times may be quoted; nothing else that is a number may, nor may metric names. Which words are
metric names depends on *your* dimensions, so the detector is generated from what the describer is shown in the
`[Data]` block: acronyms in a dimension's `display` / `scale` / event `describe.line` (`STOI`, `SNR`), the extra
fields that line prints and their unit (`snr`, `dB`), the labeler id and field of a scalar `source` (`nisqa`, `mos`; not when the word is itself a
dimension name such as `noise`), `4/5` and `3 out of five` for every declared integer scale, `score of 3`,
percentages, and any number left once the time expressions are removed. The stage-1 answer text
(`params.target`) is not shown to the describer and adds nothing, so editing it never changes the detector. Nothing
is added by hand: a word the declarations do not produce is not a leak. Remove what is an ordinary word in your texts, or switch the number
rule off:

```yaml
describe:
  leak:
    ignore_tokens: [score]
    numbers: true
```

The patterns in force are printed by `collect` and stored in its report, so nobody has to guess.

**Nothing is dropped silently.** `steps/describe.collect/collect_report.json` lists every dropped and every
repaired id with its reasons. `describe.collect.max_dropped` (a fraction of the clips; package default **0**)
is the share that may end up without a description. It is *reported* by `collect` — the command exits 1 above
it, the step still completes so that `regenerate` can read the drops — and *enforced* by `dataset`, which
refuses to build above it. A clip without a description is absent from `dataset` and listed in
`steps/dataset/dataset_report.json`.

`describe regenerate` re-asks the dropped clips with a corrective paragraph appended to their prompt
(`describe.regenerate.corrective`, a text file) and optional backend overrides; its records replace the dropped
ones in `dataset`. With a greedy backend one round decides; `rounds` matters only when the override samples
(`backend: {temperature: 0.7}`). If `dataset` already completed, it is stale after a regeneration and needs `--fresh`.

### Generation at scale

`generate` hands `describe.backend.chunk` prompts to one backend call and checkpoints after each, so a killed
job loses at most one chunk. For data parallelism run one shard per GPU, then merge:

```
CUDA_VISIBLE_DEVICES=0 autosqa datagen describe generate --run runs/x --shard 0/4 &
...
autosqa datagen describe generate --run runs/x          # no --shard: merges, asks whatever is still missing
```

The `vllm` backend enables prefix caching (every prompt shares the system text and the example block), switches
the model's thinking mode off through `chat_template_kwargs: {enable_thinking: false}` and passes anything
under `engine_args:` / `sampling_args:` straight to `vllm.LLM` / `vllm.SamplingParams`.

**Failed requests** (an API that keeps answering 500, a prompt the server rejects) are records with `error`
set. With `max_error_rate: 0` (default) the run stops at the next chunk boundary; the answers you already paid
for are kept. Run the same command again and only the failed requests are asked again. With a higher
threshold the step completes with its failures (they become `generation_failed` drops in `collect`);
`--retry-failed` asks them again later. The `openai_compat` backend retries HTTP 408/409/425/429/5xx, timeouts
and connection errors `max_retries` times, waits as long as the server's `Retry-After` header says (otherwise
`retry_base_delay × 2^attempt`, capped by `max_retry_delay`), treats 400/413/422 as a per-request failure without
retrying, and aborts at once on 401/403/404, which no retry can fix.

## Configuration reference

Editing a sub-section makes stale only the steps listed next to it (`describe.prompts` is read by seed, prompts,
collect and regenerate; `describe.leak` by fewshot, collect and regenerate; `describe.examples` by prompts, collect and
regenerate); a gate (`max_error_rate`, `max_dropped`) makes nothing stale. Paths are relative to your preset file.
A key that is not listed here is an error.

| Key | Default | Meaning |
|---|---|---|
| `describe.prompts.system` / `.task` / `.data` | required | the three text files |
| `describe.seed.backend` | required | `{use: <backend>, ...}` for the seed descriptions |
| `describe.seed.per_cell` | required | clips drawn per cell |
| `describe.seed.spread_by` | `null` | scalar dimension to spread the draw over |
| `describe.seed.splits` | `null` (all) | restrict the candidates to these speech splits |
| `describe.seed.max_error_rate` | `0` | tolerated share of failed requests |
| `describe.fewshot.pick` | `[]` | the ids you chose (`--pick` writes it) |
| `describe.fewshot.min_words` / `max_words` / `target_words` | `80` / `220` / `150` | length filter and the length the ranking leans to |
| `describe.fewshot.shortlist` | `5` | candidates shown per cell |
| `describe.fewshot.one_per_cell` | `true` | the pick must hold exactly one example per cell |
| `describe.examples.file` | required | a hand-made or shipped few-shot JSON (`[{id, record, description}]`), or `null` (zero-shot, or `use_step`) |
| `describe.examples.use_step` | `false` | `true`: the examples are the file `describe.fewshot` wrote (`--pick ... --use` sets it); together with a `file` it is an error |
| `describe.examples.exclude_clips` | `false` | example clips keep the example's description |
| `describe.backend` | required | `{use: <backend>, ...}` for production |
| `describe.generate.max_error_rate` | `0` | tolerated share of failed requests |
| `describe.collect.min_words` / `max_words` | `25` / `null` | length limits |
| `describe.collect.repair_min_words` | `60` | minimum length of a truncated description |
| `describe.collect.single_paragraph` | `true` | |
| `describe.collect.span_tolerance` | `0.15` | seconds a stated boundary may be off |
| `describe.collect.max_dropped` | `0` | share of clips that may lack a description (enforced by `dataset`) |
| `describe.leak.ignore_tokens` / `numbers` | `[]` / `true` | see "Leaks" |
| `describe.regenerate.corrective` | required for `regenerate` | text file appended to the prompt |
| `describe.regenerate.rounds` / `max_error_rate` / `backend` | `3` / `0` / `{}` | `backend` overrides `describe.backend` |
| `describe.audit.max_empty`, `max_leak`, `max_runon`, `max_example_overlap`, `max_unsupported_span`, `max_shape` | `0` | audit gates (shares of the records); `shape` = every other reason the checker computes (`think_residue`, `multi_paragraph`, `too_short`, `too_long`, `truncated_too_short`), so tightening `collect` limits later or hand-made records cannot pass unnoticed |
| `describe.audit.overlap_ngram` | `12` | words; see below (`null` switches it off) |

Backend parameters (`chunk` is accepted by all):

| Backend | Parameters (default) |
|---|---|
| `vllm` | `model` (required), `max_new_tokens` (1024), `max_model_len` (4096), `gpu_memory_utilization` (0.9), `max_num_seqs` (256), `temperature` (0), `stop` ([]), `chunk` (8000), `chat_template_kwargs` ({enable_thinking: false}), `engine_args` ({}), `sampling_args` ({}) |
| `transformers` | `model` (required), `max_new_tokens` (1024), `temperature` (0), `batch_size` (8), `torch_dtype` (bfloat16), `stop` ([]), `chunk` (256), `chat_template_kwargs`, `model_args` ({}), `generate_args` ({}) |
| `openai_compat` | `base_url`, `model`, `api_key_env` (all required), `max_tokens` (8192), `temperature` (null = provider default), `concurrency` (8), `max_retries` (5), `timeout` (600), `retry_base_delay` (1.0), `max_retry_delay` (60), `extra_body` ({}), `chunk` (64) |

Install what you use: `pip install 'autosqa[vllm]'`, `'autosqa[hf]'` (transformers). `openai_compat` needs
nothing beyond the standard library. A backend whose package is missing fails in `setup()` with the `pip` line.

## The audit

`autosqa datagen describe audit --run runs/x` reads the complete, up-to-date `dataset` step and runs the
detectors of `collect` again, read-only, with the same code: `empty`, `leak`, `runon`, `example_overlap` (a
stated span that is an example's event, not the clip's), `unsupported_span` and `shape` (every
other reason the checker computes: `think_residue`, `multi_paragraph`, `too_short`, `too_long`,
`truncated_too_short` -- so a record that would not pass `collect` today never passes the audit). It writes
`runs/x/reports/describe_audit.json` (all offending ids per detector, word statistics, the patterns in force),
prints a block and exits 1 when any share is above its `describe.audit.max_*` threshold (default 0).

It also reports, as information only, the share of descriptions that repeat a run of `overlap_ngram` words of
an example verbatim. Descriptions written from worked examples share much of their phrasing — in the reference
dataset most descriptions share such a run with one of the four examples — so this is a style indicator, not a
defect count, and it has no gate.

Run the audit after every regeneration: the repair is a post-generation step, so freshly generated text is
clean only after it has passed through `collect`.

## Record fields

| Step | Fields |
|---|---|
| `describe.seed` | `id, cell, system, prompt, description\|null, error\|null, record` (the extract record) |
| `describe.fewshot` | `id, cell, kept, dropped_by, words, dim_covered, dim_missing[], events_gt, events_cited, events_invented, rank, picked` |
| `describe.prompts` | `id, system, user, example_ids[], skip` (`skip: "fewshot_example"` when the clip is not sent) |
| `describe.generate` | `id, raw, error, skip, finish_reason` |
| `describe.collect` | `id, description\|null, status, reasons[], source` (`model` or `fewshot_example`) |
| `describe.regenerate` | `id, description\|null, status, reasons[], rounds, error, source` (`regenerate`) |
| `dataset` | the `extract` record + `<text dimension name>` (`description` in the shipped dimensions) |

## When something stops

| Message | What to do |
|---|---|
| `missing required key (... describe.seed.per_cell)` | add the key; nothing has a hidden default |
| `unknown key(s) [...]; accepted: [...]` | a typo in `run.yaml` |
| `backend ... does not accept [...]` | a typo in a backend's parameters; the accepted keys are listed |
| `... needs the Python package 'vllm' ... pip install 'autosqa[vllm]'` | install the extra |
| `environment variable X is not set` | export the API key in the variable named by `api_key_env` |
| `N request(s) failed ... above describe.generate.max_error_rate` | fix the cause and run the command again (only the failed requests are asked again), or raise the threshold (a gate: nothing becomes stale) |
| `is complete but no longer passes its gate(s)` | a `max_error_rate` / `max_dropped` was lowered below what the complete step measured | raise it back, or `--retry-failed` |
| `step 'describe.prompts' is stale ... external file 'examples' changed` | you edited a prompt input; re-run with `--fresh` (downstream steps are discarded with it) |
| `dropped share ... is above describe.collect.max_dropped` | look at `collect_report.json`; run `describe regenerate`, or accept the loss by raising the threshold (a gate: nothing becomes stale) |
| `the pick must hold exactly one example of every cell` | pick one survivor per cell, or set `one_per_cell: false` |
| `unknown placeholder '{x}' in the data template` | `describe_data.txt` names a dimension you did not declare |
