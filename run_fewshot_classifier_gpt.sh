#!/usr/bin/env bash
set -eu

NUM_SHOTS=${1:-1}   # examples per class; default 1 (= 4 total)

OUTPUT_DIR=./inference_results/api_classifier_results/few_shot/gpt
mkdir -p "$OUTPUT_DIR"

LOG="$OUTPUT_DIR/run_$(date +%Y%m%d_%H%M%S).log"

echo "Starting GPT-5-mini few-shot classifier (online mode, ${NUM_SHOTS} shot(s) per class)..."
echo "Log: $LOG"

python fewshot_classification_gpt.py \
  --data_dir      . \
  --output_dir    "$OUTPUT_DIR" \
  --model         gpt-5-mini \
  --num_shots     "$NUM_SHOTS" \
  --mode          online \
  --val_split     0.2 \
  --seed          42 \
  --max_workers   16 \
  2>&1 | tee "$LOG"
