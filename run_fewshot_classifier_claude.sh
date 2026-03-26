#!/usr/bin/env bash
set -eu

NUM_SHOTS=${1:-1}   # examples per class; default 1 (= 4 total)

OUTPUT_DIR=./claude_fewshot_classifier_output
LOG_DIR=./logs
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

LOG="$LOG_DIR/claude_fewshot_classifier_$(date +%Y%m%d_%H%M%S).log"

echo "Starting Claude Sonnet few-shot classifier (online mode, ${NUM_SHOTS} shot(s) per class)..."
echo "Log: $LOG"

python fewshot_classification_claude.py \
  --data_dir      . \
  --output_dir    "$OUTPUT_DIR" \
  --model         claude-sonnet-4-20250514 \
  --num_shots     "$NUM_SHOTS" \
  --mode          online \
  --val_split     0.2 \
  --seed          42 \
  --max_workers   16 \
  2>&1 | tee "$LOG"
