#!/bin/bash
# Compute-node split evaluation for the frozen final MILo artifacts.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
