#!/bin/bash
# Compute-node job: verify official MILo mesh components, then regenerate the
# scaled scaffold scores for comparison. The milestone remains `none` until a
# faithful image-trained MILo path runs end-to-end.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

rm -rf outputs/milo_synthetic outputs/milo_synthetic_shifted
python method/official_milo_smoke.py --output outputs/official_milo_smoke/summary.json --n-gaussians 32

bash scripts/method.sh
bash scripts/evaluate.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction
bash scripts/evaluate_train.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction
bash scripts/evaluate_test.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction

MILO_OUTPUT_DIR=outputs/milo_synthetic_shifted \
MILO_SEED=13 \
MILO_GAUSSIANS=96 \
MILO_TARGET_POINTS=1800 \
MILO_PRETRAIN_STEPS=90 \
MILO_STEPS=180 \
bash scripts/method.sh
bash scripts/evaluate.sh outputs/milo_synthetic_shifted/milo_synthetic_outputs.npz synthetic_surface_reconstruction_shifted --merge
bash scripts/evaluate_train.sh outputs/milo_synthetic_shifted/milo_synthetic_outputs.npz synthetic_surface_reconstruction_shifted --merge
bash scripts/evaluate_test.sh outputs/milo_synthetic_shifted/milo_synthetic_outputs.npz synthetic_surface_reconstruction_shifted --merge

python validate.py --compare
