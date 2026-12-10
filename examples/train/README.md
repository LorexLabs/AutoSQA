# Training and inference with ms-swift

These scripts reproduce the AutoSQA-1k paper recipe for Qwen2.5-Omni-3B. They are deliberately small examples,
not a scheduler or checkpoint-management framework. Install the optional dependencies and export a completed run:

```bash
pip install -e '.[swift]'
autosqa data export --run runs/my_run
```

The recipe uses FlashAttention 2 with padding-free batches (`--attn_impl flash_attn`, the value of the paper's
run); verify that ms-swift finds a FlashAttention 2 implementation on your platform before starting a full run. The
paper environment used ms-swift 4.1.2.

The training recipe uses four GPU processes, per-device batch size 8 and gradient accumulation 2, for an effective
batch size of 64. Each process uses eight data-loader workers; budget 32 loader workers plus modest main-process
headroom and run on a GPU compute node. The scripts cap OpenMP, MKL and OpenBLAS at one thread per process to avoid
CPU oversubscription. Measure throughput and GPU utilization before scaling the allocation for a different machine.

Stage 1 trains all Stage-1 tasks for one epoch:

```bash
DATA_ROOT=runs/my_run/export \
OUTPUT_DIR=outputs/stage1 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
examples/train/stage1_lora.sh
```

Stage 2 starts a fresh optimizer and scheduler while loading the completed Stage-1 LoRA as a trainable adapter. It
uses the exported description-plus-replay mix, not the description rows alone:

```bash
DATA_ROOT=runs/my_run/export \
STAGE1_ADAPTER=outputs/stage1/checkpoint-N \
OUTPUT_DIR=outputs/stage2 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
examples/train/stage2_lora.sh
```

Set `MODEL` if the base model is stored locally; otherwise it defaults to `Qwen/Qwen2.5-Omni-3B`. The paper recipe
and its non-obvious optimizer, precision, freeze and seed settings are explicit in the scripts rather than inherited
from the installed ms-swift version. Stage 2's 424-step checkpoint interval is specific to the paper's 271,139-row
replay mix (4,237 steps); change only that storage cadence when using a differently sized dataset.

Inference runs one held-out split and immediately converts ms-swift's position-only output to AutoSQA's
`{id, response}` prediction JSONL:

```bash
DATA_ROOT=runs/my_run/export \
ADAPTER=outputs/stage2/checkpoint-N \
OUTPUT_DIR=outputs/predictions \
CUDA_VISIBLE_DEVICES=0 \
examples/train/infer_swift.sh stage1

DATA_ROOT=runs/my_run/export \
ADAPTER=outputs/stage2/checkpoint-N \
OUTPUT_DIR=outputs/predictions \
CUDA_VISIBLE_DEVICES=0 \
examples/train/infer_swift.sh stage2
```

The defaults are batch 64, the Transformers backend with SDPA, temperature 0, and at most 256 new tokens for
Stage 1 or 320 for Stage 2. Use the resulting `stage1.predictions.jsonl` and `stage2.predictions.jsonl` with
`autosqa eval indomain`.
