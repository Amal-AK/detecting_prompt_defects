#!/usr/bin/env bash
set -eu

OUTPUT_DIR=./claude_classifier_output
LOG_DIR=./logs
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

LOG="$LOG_DIR/claude_classifier_$(date +%Y%m%d_%H%M%S).log"

echo "Starting Claude Sonnet classifier (batch mode)..."
echo "Log: $LOG"

python classification_by_prompting_claude.py \
  --data_dir      . \
  --output_dir    "$OUTPUT_DIR" \
  --model         claude-sonnet-4-20250514 \
  --mode          batch \
  --val_split     0.2 \
  --seed          42 \
  --poll_interval 60 \
  2>&1 | tee "$LOG"
