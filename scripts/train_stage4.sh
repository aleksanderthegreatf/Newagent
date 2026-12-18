#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

STEPS_PER_CHUNK="${1:-1000}"
TOTAL_STEPS="${2:-25000}"
DONE=0

echo "Stage 4 long training: $TOTAL_STEPS steps in chunks of $STEPS_PER_CHUNK"
echo "Safe to Ctrl-C anytime; rerun the same command to resume."
while [ "$DONE" -lt "$TOTAL_STEPS" ]; do
  PYTHONPATH=src python3 -m ai_agent.local_model.train \
    --corpus corpus/stage4_corpus.txt \
    --out checkpoints/model_v2 \
    --steps "$STEPS_PER_CHUNK" \
    --d-model 128 --layers 4 --heads 4 --context 512 --batch-size 16 \
    --lr 3e-4 \
    --init-from checkpoints/model_v2 \
    --log-every 100
  DONE=$((DONE + STEPS_PER_CHUNK))
  echo "=== completed $DONE / $TOTAL_STEPS steps ==="
done
echo "Stage 4 complete."
