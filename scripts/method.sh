#!/bin/bash
# Run the faithful scaled image-supervised MILo core reproduction.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

python method/milo_core/faithful_milo.py \
  --output-dir "${MILO_OUTPUT_DIR:-outputs/milo_synthetic}" \
  --gaussians "${MILO_GAUSSIANS:-72}" \
  --pivot-gaussians "${MILO_PIVOT_GAUSSIANS:-72}" \
  --target-points "${MILO_TARGET_POINTS:-1600}" \
  --pretrain-steps "${MILO_PRETRAIN_STEPS:-80}" \
  --steps "${MILO_STEPS:-160}" \
  --retriangulate-every "${MILO_RETRIANGULATE_EVERY:-40}" \
  --image-resolution "${MILO_IMAGE_RESOLUTION:-32}" \
  --init-noise "${MILO_INIT_NOISE:-0.12}" \
  --pretrain-lr "${MILO_PRETRAIN_LR:-0.020}" \
  --lr "${MILO_LR:-0.018}" \
  --geom-lr "${MILO_GEOM_LR:-0.0015}" \
  --sdf-lr "${MILO_SDF_LR:-0.040}" \
  --max-edge "${MILO_MAX_EDGE:-0.28}" \
  --face-depth-tolerance "${MILO_FACE_DEPTH_TOLERANCE:-0.16}" \
  --face-opacity-threshold "${MILO_FACE_OPACITY_THRESHOLD:-0.04}" \
  --face-min-views "${MILO_FACE_MIN_VIEWS:-2}" \
  --seed "${MILO_SEED:-7}"
