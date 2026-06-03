#!/bin/bash
# Run the scaled MILo core reproduction.

set -e

cd /home/user

python method/milo_core/synthetic_milo.py \
  --output-dir outputs/milo_synthetic \
  --gaussians "${MILO_GAUSSIANS:-72}" \
  --target-points "${MILO_TARGET_POINTS:-1200}" \
  --steps "${MILO_STEPS:-180}" \
  --retriangulate-every "${MILO_RETRIANGULATE_EVERY:-40}" \
  --lr "${MILO_LR:-0.030}" \
  --max-edge "${MILO_MAX_EDGE:-0.20}" \
  --sdf-surface-weight "${MILO_SDF_SURFACE_WEIGHT:-0.70}" \
  --erosion-weight "${MILO_EROSION_WEIGHT:-0.08}" \
  --offset-weight "${MILO_OFFSET_WEIGHT:-0.01}" \
  --seed "${MILO_SEED:-7}"
