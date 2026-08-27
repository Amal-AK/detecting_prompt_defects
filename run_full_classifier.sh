#!/bin/bash
SEED=${1:-42}
GPU=${2:-0}
OUTPUT_DIR=./inference_results/qwen_full_classifier_outputs/seed${SEED}
mkdir -p "$OUTPUT_DIR"
LOG="$OUTPUT_DIR/run_$(date +%Y%m%d_%H%M%S).log"

CUDA_VISIBLE_DEVICES=$GPU python train_full_classifier.py \
  --data_dir . \
  --output_dir "$OUTPUT_DIR" \
  --model_name Qwen/Qwen2.5-Coder-1.5B \
  --max_length 512 \
  --batch_size 4 \
  --epochs 20 \
  --patience 5 \
  --lr 2e-5 \
  --dropout 0.1 \
  --val_split 0.2 \
  --seed $SEED \
  --tsne \
  2>&1 | tee "$LOG"
