#!/bin/bash
# Compute-node job: verify official MILo mesh components, then run the faithful
# scaled image-trained MILo reproduction and evaluate the resulting artifacts.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

rm -rf outputs/milo_synthetic
python method/official_milo_smoke.py --output outputs/official_milo_smoke/summary.json --n-gaussians 32

bash scripts/method.sh
bash scripts/evaluate.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction
bash scripts/evaluate_train.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction
bash scripts/evaluate_test.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction

python validate.py --compare
