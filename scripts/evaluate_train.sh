#!/bin/bash
# Visible train-slice evaluation. Mirrors scripts/evaluate.sh's artifact /
# experiment / --merge contract but writes scoring/scores_train.json.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p scoring

ARTIFACT="${1:-}"
EXPERIMENT="${2:-synthetic_surface_reconstruction}"
MERGE_FLAG="${3:-}"

if [ -n "$ARTIFACT" ]; then
  if [ "$MERGE_FLAG" = "--merge" ]; then
    python eval/train/evaluate.py \
      --artifact "$ARTIFACT" \
      --scores scoring/scores_train.json \
      --experiment "$EXPERIMENT" \
      --merge
  else
    python eval/train/evaluate.py \
      --artifact "$ARTIFACT" \
      --scores scoring/scores_train.json \
      --experiment "$EXPERIMENT"
  fi
else
  python eval/train/evaluate.py \
    --scores scoring/scores_train.json
fi
