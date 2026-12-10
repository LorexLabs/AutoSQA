#!/usr/bin/env bash
# Paper recipe: four GPU processes x batch 8 x accumulation 2 = effective batch 64.
# Run on a GPU compute node with four visible GPUs; budget 32 loader workers plus headroom.
set -euo pipefail

: "${DATA_ROOT:?set DATA_ROOT to an 'autosqa data export' directory}"
: "${OUTPUT_DIR:?set OUTPUT_DIR for the stage-1 checkpoints}"
MODEL="${MODEL:-Qwen/Qwen2.5-Omni-3B}"

for rows in "$DATA_ROOT/stage1/train.jsonl" "$DATA_ROOT/stage1/val_small.jsonl"; do
    if [[ ! -s "$rows" ]]; then
        echo "error: missing or empty training rows: $rows" >&2
        exit 1
    fi
done

export NPROC_PER_NODE=4
export ENABLE_AUDIO_OUTPUT=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

swift sft \
    --model "$MODEL" \
    --dataset "$DATA_ROOT/stage1/train.jsonl" \
    --val_dataset "$DATA_ROOT/stage1/val_small.jsonl" \
    --tuner_type lora \
    --num_train_epochs 1 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --per_device_eval_batch_size 16 \
    --learning_rate 2e-4 \
    --lr_scheduler_type cosine \
    --optim adamw_torch_fused \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-8 \
    --weight_decay 0.1 \
    --warmup_steps 0 \
    --lora_rank 16 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --max_grad_norm 1.0 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --max_length 2048 \
    --attn_impl flash_attn \
    --padding_free true \
    --bf16 true \
    --seed 42 \
    --data_seed 42 \
    --add_version false \
    --eval_strategy steps \
    --eval_steps 1000 \
    --eval_on_start true \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 3 \
    --load_best_model_at_end false \
    --logging_steps 10 \
    --dataloader_num_workers 8 \
    --lazy_tokenize true \
    --output_dir "$OUTPUT_DIR"
