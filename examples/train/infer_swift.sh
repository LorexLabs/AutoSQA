#!/usr/bin/env bash
# Run one held-out split with the paper's deterministic decoding settings, then
# join ms-swift's positional results back to AutoSQA row ids.
set -euo pipefail

STAGE="${1:?usage: infer_swift.sh stage1|stage2}"
: "${DATA_ROOT:?set DATA_ROOT to an 'autosqa data export' directory}"
: "${ADAPTER:?set ADAPTER to the trained LoRA adapter directory}"
: "${OUTPUT_DIR:?set OUTPUT_DIR for inference results}"
MODEL="${MODEL:-Qwen/Qwen2.5-Omni-3B}"

case "$STAGE" in
    stage1)
        ROWS="$DATA_ROOT/stage1/test.jsonl"
        MAX_NEW_TOKENS=256
        ;;
    stage2)
        ROWS="$DATA_ROOT/stage2/test.jsonl"
        MAX_NEW_TOKENS=320
        ;;
    *)
        echo "error: stage must be 'stage1' or 'stage2'" >&2
        exit 2
        ;;
esac

if [[ ! -s "$ROWS" ]]; then
    echo "error: missing or empty inference rows: $ROWS" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
SWIFT_RESULT="${SWIFT_RESULT:-$OUTPUT_DIR/$STAGE.swift.jsonl}"
PREDICTIONS="${PREDICTIONS:-$OUTPUT_DIR/$STAGE.predictions.jsonl}"

export NPROC_PER_NODE=1
export ENABLE_AUDIO_OUTPUT=0

swift infer \
    --model "$MODEL" \
    --adapters "$ADAPTER" \
    --val_dataset "$ROWS" \
    --infer_backend transformers \
    --attn_impl sdpa \
    --max_batch_size 64 \
    --temperature 0 \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --result_path "$SWIFT_RESULT"

autosqa eval convert --rows "$ROWS" --swift "$SWIFT_RESULT" --out "$PREDICTIONS"
