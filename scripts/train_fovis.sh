#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}
DATASET_CONFIG=${DATASET_CONFIG:-scripts/datasets.json}
OUTPUT_DIR=${OUTPUT_DIR:-output/fovis-8b}
NUM_GPUS=${NUM_GPUS:-4}
torchrun --nproc_per_node="$NUM_GPUS" train_qwen.py \
  --deepspeed scripts/zero2.json \
  --model_name_or_path "$MODEL_PATH" --dataset_config "$DATASET_CONFIG" \
  --dataset_use "${DATASET_USE:-geollava}" --output_dir "$OUTPUT_DIR" \
  --use_fovis True --fovis_chunk_size 256 --fovis_topk 3 --fovis_alpha 0.0 \
  --num_train_epochs "${EPOCHS:-1}" --bf16 True --tf32 True \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
  --learning_rate 2e-5 --weight_decay 0.0 --warmup_ratio 0.05 --lr_scheduler_type cosine \
  --model_max_length 20000 --max_pixels 16777216 --min_pixels 1024 \
  --lora_enable True --lora_r 64 --lora_alpha 128 --lora_dropout 0.05 \
  --gradient_checkpointing False --remove_unused_columns False \
  --save_strategy steps --save_steps 100 --save_total_limit 2 --logging_steps 10 \
  --report_to none --seed 42 "$@"
