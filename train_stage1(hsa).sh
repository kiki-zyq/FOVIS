#!/bin/bash
# Qwen3-VL-HSA Training Script
# Usage: bash train_stage1.sh

set -e

# ========== Environment Setup ==========
export CUDA_VISIBLE_DEVICES=0,1
export TOKENIZERS_PARALLELISM=false

# ========== Model & Data Paths ==========
MODEL_PATH="Qwen/Qwen3-VL-2B-Instruct"
DATA_PATH="/home/u2023312303/XLRS/data/GeoLLaVA-Data/geollava_raw_format/ft3_whole_shuffle_fill_in_blank.json"
IMAGE_FOLDER="/home/u2023312303/XLRS/data/GeoLLaVA-Data/geollava_raw_format/jpg_images"
OUTPUT_DIR="./outputs/qwen3_vl_hsa_2B_learnable"

# ========== HSA Configuration ==========
ENABLE_HSA=True
CHUNK_SPATIAL_SIZE=8
CHUNK_TOPK=8
HSA_LAYERS="8 16 24"
PREFER_TRITON=False
ENABLE_GUMBEL_NOISE=True
ENABLE_SOFTMAX=True

# ========== Training Hyperparameters ==========
BATCH_SIZE=1
GRAD_ACCUM=8
LEARNING_RATE=5e-5
EPOCHS=3
MAX_LENGTH=8192

# ========== Validation Settings ==========
VALIDATION_SPLIT=0.02
VAL_SEED=42

# ========== Evaluation & Saving Strategy ==========
EVAL_STRATEGY="steps"
EVAL_STEPS=100
SAVE_STEPS=100
SAVE_TOTAL_LIMIT=5
METRIC_FOR_BEST="eval_loss"

# ========== Resolution Configuration ==========
MAX_PIXELS=$((32 * 1024 * 1024))
MIN_PIXELS=$((256 * 256))

echo "=========================================="
echo "Qwen3-VL-HSA Training - Learnable Top-K with Validation"
echo "=========================================="
echo "Model: $MODEL_PATH"
echo "HSA Enabled: $ENABLE_HSA"
echo "Gumbel Noise: $ENABLE_GUMBEL_NOISE"
echo "Chunk Size: ${CHUNK_SPATIAL_SIZE}x${CHUNK_SPATIAL_SIZE}"
echo "Max Resolution: ~$(python3 -c "print(int((${MAX_PIXELS})**0.5))")x$(python3 -c "print(int((${MAX_PIXELS})**0.5))")"
echo "Validation Split: ${VALIDATION_SPLIT} (2%)"
echo "Save Strategy: Keep best ${SAVE_TOTAL_LIMIT} models by ${METRIC_FOR_BEST}"
echo "Output: $OUTPUT_DIR"
echo "=========================================="

# ========== DeepSpeed Training ==========
deepspeed --num_gpus=2 train_qwen3_vl_hsa.py \
    --deepspeed ds_config.json \
    --model_name_or_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --image_folder "$IMAGE_FOLDER" \
    --output_dir "$OUTPUT_DIR" \
    --enable_hsa $ENABLE_HSA \
    --chunk_spatial_size $CHUNK_SPATIAL_SIZE \
    --chunk_topk $CHUNK_TOPK \
    --hsa_layer_indices $HSA_LAYERS \
    --prefer_triton $PREFER_TRITON \
    --enable_gumbel_noise $ENABLE_GUMBEL_NOISE \
    --enable_softmax $ENABLE_SOFTMAX \
    --validation_split $VALIDATION_SPLIT \
    --val_seed $VAL_SEED \
    --num_train_epochs $EPOCHS \
    --per_device_train_batch_size $BATCH_SIZE \
    --per_device_eval_batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --learning_rate $LEARNING_RATE \
    --max_length $MAX_LENGTH \
    --max_pixels $MAX_PIXELS \
    --min_pixels $MIN_PIXELS \
    --eval_strategy $EVAL_STRATEGY \
    --eval_steps $EVAL_STEPS \
    --save_strategy steps \
    --save_steps $SAVE_STEPS \
    --save_total_limit $SAVE_TOTAL_LIMIT \
    --load_best_model_at_end True \
    --metric_for_best_model $METRIC_FOR_BEST \
    --greater_is_better False \
    --weight_decay 0.01 \
    --warmup_ratio 0.1 \
    --max_grad_norm 1.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.98 \
    --lr_scheduler_type cosine \
    --logging_steps 5 \
    --bf16 True \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --report_to tensorboard \
    --freeze_vision_tower True \
    --freeze_language_model True \
    --freeze_lm_head True \
    --train_hsa_only False \
    --remove_unused_columns False \
    2>&1 | tee training_hsa_learnable.log

echo "=========================================="
echo "Training completed!"
echo "Best model saved based on validation loss"
echo "Check logs: training_hsa_learnable.log"
echo "Tensorboard: tensorboard --logdir $OUTPUT_DIR"
echo "=========================================="
