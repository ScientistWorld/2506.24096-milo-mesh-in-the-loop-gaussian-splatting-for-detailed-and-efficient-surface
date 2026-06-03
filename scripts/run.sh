#!/bin/bash
# Compute-node smoke reproduction for the scaled MILo core benchmark.

set -e

cd /home/user

export MILO_STEPS="${MILO_STEPS:-160}"
export MILO_GAUSSIANS="${MILO_GAUSSIANS:-72}"
export MILO_TARGET_POINTS="${MILO_TARGET_POINTS:-1200}"

bash scripts/method.sh
bash scripts/evaluate.sh outputs/milo_synthetic/milo_synthetic_outputs.npz
python validate.py --compare
