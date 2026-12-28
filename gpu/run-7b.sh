#!/usr/bin/env bash
# Stage 7b: run the 6d/6e/6f adapters on ARTEX worker lifecycles (about 3 minutes each).
# Build the test file first: uv run python -m apt_next_step.stage7b build
set -euo pipefail
t=../data/mizan/derived/7b
a=../data/lance/6d/seed0
cd gpu
run() {  # adapter run, extra predict flags
  if [ -f $t/predictions-$1.jsonl ] && [ "$(wc -l < $t/predictions-$1.jsonl)" -eq "$(wc -l < $t/test.jsonl)" ]; then
    echo "[7b] $1 already done"; return
  fi
  PYTHONUNBUFFERED=1 uv run python predict.py $t --adapter $a/$1/adapter --out predictions-$1.jsonl "${@:2}" > $t/predict-$1.log 2>&1
  echo "[7b] $1 done"
}
run random
run random-code --bf16
run random-bare --bf16 --bare-prompt
run grouped
