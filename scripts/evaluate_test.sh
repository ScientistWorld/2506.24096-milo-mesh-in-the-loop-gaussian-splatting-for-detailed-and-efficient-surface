#!/bin/bash
# Held-out test-slice evaluation. Mirrors scripts/evaluate.sh's artifact /
# experiment / --merge contract but writes scoring/scores_test.json.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p scoring

ARTIFACT="${1:-}"
EXPERIMENT="${2:-synthetic_surface_reconstruction}"
MERGE_FLAG="${3:-}"

if [ -n "$ARTIFACT" ]; then
  if [ "$MERGE_FLAG" = "--merge" ]; then
    python eval/test/evaluate.py \
      --artifact "$ARTIFACT" \
      --scores scoring/scores_test.json \
      --experiment "$EXPERIMENT" \
      --train-scores scoring/scores_train.json \
      --merge
  else
    python eval/test/evaluate.py \
      --artifact "$ARTIFACT" \
      --scores scoring/scores_test.json \
      --experiment "$EXPERIMENT" \
      --train-scores scoring/scores_train.json
  fi
else
  python eval/test/evaluate.py \
    --scores scoring/scores_test.json \
    --train-scores scoring/scores_train.json
fi
