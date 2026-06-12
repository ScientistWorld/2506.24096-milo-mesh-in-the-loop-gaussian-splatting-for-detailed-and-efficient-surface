#!/bin/bash
# Compute-node job: run the scaled image-supervised MILo reproduction and score it.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

bash scripts/method.sh
bash scripts/evaluate.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction

MILO_OUTPUT_DIR=outputs/milo_synthetic_shifted \
MILO_SEED=13 \
MILO_GAUSSIANS=96 \
MILO_TARGET_POINTS=1800 \
MILO_PRETRAIN_STEPS=90 \
MILO_STEPS=180 \
bash scripts/method.sh
bash scripts/evaluate.sh outputs/milo_synthetic_shifted/milo_synthetic_outputs.npz synthetic_surface_reconstruction_shifted --merge

python validate.py --compare
