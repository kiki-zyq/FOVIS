#!/bin/bash

# bash scripts/train_fovis.sh
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=0,1,2,3
NUM_GPUS=4

MODEL_PATH="Qwen/Qwen3-VL-2B-Instruct"
DATASET="geollava"
OUTPUT_DIR="./output/qwen3vl-fovis-2b"

BATCH_SIZE_PER_GPU=1
GRAD_ACCUM_STEPS=4
LEARNING_RATE=2e-5
NUM_EPOCHS=2
MAX_LENGTH=16384
max_pixels=16777216

USE_FOVIS=True
FOVIS_CHUNK_SIZE=512
FOVIS_TOPK=3


LORA_ENABLE=true
LORA_R=64
LORA_ALPHA=128
LORA_DROPOUT=0.05

export WANDB_PROJECT="qwen3vl-fovis-geollava"
export WANDB_RUN_NAME="fovis-4gpu-cs${FOVIS_CHUNK_SIZE}-k${FOVIS_TOPK}"
EFFECTIVE_BATCH=$((NUM_GPUS * BATCH_SIZE_PER_GPU * GRAD_ACCUM_STEPS))

echo "================================================"
echo "Training on GeoLLaVA (4 GPU)"
echo "================================================"
echo "Model: $MODEL_PATH"
echo "Dataset: $DATASET"
echo "Output: $OUTPUT_DIR"
echo "GPUs: $NUM_GPUS"
echo "Batch per GPU: $BATCH_SIZE_PER_GPU"
echo "Gradient accumulation: $GRAD_ACCUM_STEPS"
echo "Effective batch size: $EFFECTIVE_BATCH"
echo "FOVIS: chunk_size=$FOVIS_CHUNK_SIZE, topk=$FOVIS_TOPK"
echo "LoRA: r=$LORA_R, alpha=$LORA_ALPHA, dropout=$LORA_DROPOUT"
echo "================================================"

deepspeed --num_gpus=$NUM_GPUS train_qwen.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path $MODEL_PATH \
    --dataset_use $DATASET \
    --output_dir $OUTPUT_DIR \
    --use_fovis $USE_FOVIS \
    --fovis_chunk_size $FOVIS_CHUNK_SIZE \
    --fovis_topk $FOVIS_TOPK \
    --bf16 True \
    --num_train_epochs $NUM_EPOCHS \
    --per_device_train_batch_size $BATCH_SIZE_PER_GPU \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --eval_strategy "no" \
    --save_strategy "steps" \
    --save_steps 100 \
    --save_total_limit 1 \
    --learning_rate $LEARNING_RATE \
    --weight_decay 0.0 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --model_max_length $MAX_LENGTH \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --report_to wandb \
    --tune_mm_vision False \
    --tune_mm_mlp False \
    --tune_mm_llm True \
    --lora_enable $LORA_ENABLE \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout $LORA_DROPOUT \
    --max_pixels $max_pixels \
    --seed 42
