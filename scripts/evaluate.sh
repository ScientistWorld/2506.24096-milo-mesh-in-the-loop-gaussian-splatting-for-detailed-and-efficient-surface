#!/bin/bash
# Score every method under outputs/meshes/ on the visible training scenes and
# write scoring/scores.json (same measurement as the hidden test, on train).
# Uses only eval/ code; never imports method/.
set -e
cd /home/user
python eval/train/evaluate.py --scores scoring/scores.json "$@"
