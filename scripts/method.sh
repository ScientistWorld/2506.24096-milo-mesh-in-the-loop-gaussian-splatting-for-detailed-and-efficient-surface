#!/bin/bash
# Run the scaled image-supervised MILo core reproduction.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

python method/milo_core/image_milo.py \
  --output-dir "${MILO_OUTPUT_DIR:-outputs/milo_synthetic}" \
  --gaussians "${MILO_GAUSSIANS:-84}" \
  --target-points "${MILO_TARGET_POINTS:-1600}" \
  --pretrain-steps "${MILO_PRETRAIN_STEPS:-80}" \
  --steps "${MILO_STEPS:-160}" \
  --retriangulate-every "${MILO_RETRIANGULATE_EVERY:-40}" \
  --image-resolution "${MILO_IMAGE_RESOLUTION:-32}" \
  --init-noise "${MILO_INIT_NOISE:-0.12}" \
  --pretrain-lr "${MILO_PRETRAIN_LR:-0.020}" \
  --lr "${MILO_LR:-0.018}" \
  --scale-lr "${MILO_SCALE_LR:-0.004}" \
  --sdf-lr "${MILO_SDF_LR:-0.035}" \
  --max-edge "${MILO_MAX_EDGE:-0.22}" \
  --seed "${MILO_SEED:-7}"
