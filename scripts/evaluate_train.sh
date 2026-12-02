#!/bin/bash
# Train-split evaluation: scores every method directory under outputs/meshes/
# on the training scenes and writes scoring/scores_train.json.
set -e
cd /home/user
rm -f scoring/scores_train.json
python eval/train/evaluate.py --scores scoring/scores_train.json
