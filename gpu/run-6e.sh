#!/usr/bin/env bash
# Stage 6e: bound the gap between our retrain (41.4%) and LANCE's reported 63.7%.
#   1. bf16 inference on the seed-0 random adapter (their predict script skips 4-bit)
#   2. a pair-level split, paper settings (the leak hypothesis)
#   3. the random split with their released script's settings: rank 16, 25 epochs,
#      no accumulation, bf16 inference
# Run from the repository root.
set -euo pipefail
d=data/lance/6d/seed0
uv run python -m apt_next_step.stage6d build-pairs --seed 0
(cd gpu && PYTHONUNBUFFERED=1 uv run python predict.py ../$d/random --bf16 --out predictions-bf16.jsonl) > $d/random/predict-bf16.log 2>&1
echo "[6e] bf16 inference done"
(cd gpu && PYTHONUNBUFFERED=1 uv run python train.py ../$d/pairs) > $d/pairs/train.log 2>&1
(cd gpu && PYTHONUNBUFFERED=1 uv run python predict.py ../$d/pairs) > $d/pairs/predict.log 2>&1
echo "[6e] pairs done"
mkdir -p $d/random-code && cp $d/random/train.jsonl $d/random/test.jsonl $d/random-code/
(cd gpu && PYTHONUNBUFFERED=1 uv run python train.py ../$d/random-code --rank 16 --epochs 25 --batch 1 --accum 1) > $d/random-code/train.log 2>&1
(cd gpu && PYTHONUNBUFFERED=1 uv run python predict.py ../$d/random-code --bf16) > $d/random-code/predict.log 2>&1
echo "[6e] random-code done"
