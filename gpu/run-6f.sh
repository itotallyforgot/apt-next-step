#!/usr/bin/env bash
# Stage 6f: run 3 of 6e with their released code's prompt too (no rule line in the user turn),
# so prompt, settings, inference precision and scoring all match their scripts.
# Run from the repository root.
set -euo pipefail
d=data/lance/6d/seed0
# Safe to stop and rerun: training resumes from the last epoch checkpoint (at most
# ~13 minutes lost), and a finished adapter is not retrained.
mkdir -p $d/random-bare && cp $d/random/train.jsonl $d/random/test.jsonl $d/random-bare/
if [ ! -f $d/random-bare/adapter/adapter_config.json ]; then
  (cd gpu && PYTHONUNBUFFERED=1 uv run python train.py ../$d/random-bare --rank 16 --epochs 25 --batch 1 --accum 1 --bare-prompt --resume) >> $d/random-bare/train.log 2>&1
fi
(cd gpu && PYTHONUNBUFFERED=1 uv run python predict.py ../$d/random-bare --bf16 --bare-prompt) > $d/random-bare/predict.log 2>&1
echo "[6f] random-bare done"
