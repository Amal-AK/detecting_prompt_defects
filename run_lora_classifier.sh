#!/bin/bash
SEED=${1:-42}
GPU=${2:-0}
OUTPUT_DIR=./inference_results/qwen_lora_classifier_outputs/seed${SEED}
mkdir -p "$OUTPUT_DIR"
LOG="$OUTPUT_DIR/run_$(date +%Y%m%d_%H%M%S).log"

# NOTE: GPU selection is via CUDA_VISIBLE_DEVICES only, not --gpus — the
# script's own --gpus flag sets os.environ *after* transformers/peft have
# already touched CUDA during import, so it's a no-op in practice and can
# silently land the job on the wrong device.
CUDA_VISIBLE_DEVICES=$GPU python train_lora_classifier.py \
  --data_dir . \
  --output_dir "$OUTPUT_DIR" \
  --model_name Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --mode lora \
  --max_length 512 \
  --batch_size 32 \
  --grad_accum 4 \
  --epochs 10 \
  --patience 5 \
  --lr 2e-4 \
  --dropout 0.1 \
  --val_split 0.2 \
  --seed $SEED \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --tsne \
  2>&1 | tee "$LOG"
