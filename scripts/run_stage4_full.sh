#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
TOTAL=23000
DONE=0
LOG=/tmp/stage4.log
echo "=== stage 4 full run started $(date) ===" >> "$LOG"
while [ "$DONE" -lt "$TOTAL" ]; do
  PYTHONPATH=src python3 -u -m ai_agent.local_model.train \
    --steps 1000 --log-every 250 \
    --d-model 128 --layers 4 --heads 4 --context 512 --batch-size 16 \
    --lr 3e-4 \
    --init-from checkpoints/model_v2 \
    --corpus corpus/stage4_corpus.txt \
    --out checkpoints/model_v2 >> "$LOG" 2>&1
  if [ $? -ne 0 ]; then
    echo "training chunk failed, retrying in 60s" >> "$LOG"
    sleep 60
    continue
  fi
  DONE=$((DONE + 1000))
  echo "=== chunk complete: $DONE / $TOTAL ===" >> "$LOG"
  git add checkpoints/model_v2.part000 checkpoints/model_v2.json >> "$LOG" 2>&1
  git commit -m "Stage 4 training: +1000 steps ($DONE/$TOTAL)" >> "$LOG" 2>&1 || true
  git push origin vibe/ai-agent-db9582 >> "$LOG" 2>&1 || echo "push failed (will retry next chunk)" >> "$LOG"
  sleep 5
done
touch /tmp/stage4_done
echo "=== stage 4 COMPLETE $(date) ===" >> "$LOG"
