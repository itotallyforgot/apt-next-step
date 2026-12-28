#!/usr/bin/env bash
# Stage 6d end to end: train and predict on both splits of one seed, then score.
# Run from the repository root. Logs go next to each split's data.
set -euo pipefail
seed="${1:-0}"
uv run python -m apt_next_step.stage6d build --seed "$seed"
for split in random grouped; do
  dir="data/lance/6d/seed$seed/$split"
  (cd gpu && PYTHONUNBUFFERED=1 uv run python train.py "../$dir") > "$dir/train.log" 2>&1
  (cd gpu && PYTHONUNBUFFERED=1 uv run python predict.py "../$dir") > "$dir/predict.log" 2>&1
  echo "[6d] $split done"
done
uv run --group lance python -m apt_next_step.stage6d score --seed "$seed" | tee "results-stage6d.md"
