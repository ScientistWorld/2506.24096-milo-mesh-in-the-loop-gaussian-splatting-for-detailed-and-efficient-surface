#!/bin/bash
# Compute-node job: score the visible train and held-out test evaluation slices.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
