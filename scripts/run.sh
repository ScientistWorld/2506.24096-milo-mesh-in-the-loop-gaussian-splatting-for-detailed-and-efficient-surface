#!/bin/bash
# Compute-node job: rerun the validated MILo core reproduction end to end.
#
# This is intentionally the reusable reproduction path, not an exploratory
# hyperparameter sweep. It verifies the official MILo mesh-extraction smoke
# path, runs the scaled image-supervised MILo benchmark, evaluates the produced
# artifact, and validates the scoring files.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

rm -rf outputs/milo_synthetic
mkdir -p outputs/official_milo_smoke

python method/official_milo_smoke.py \
  --output outputs/official_milo_smoke/summary.json \
  --n-gaussians 32

bash scripts/method.sh
bash scripts/evaluate.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction
bash scripts/evaluate_train.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction
bash scripts/evaluate_test.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction
python validate.py --compare
