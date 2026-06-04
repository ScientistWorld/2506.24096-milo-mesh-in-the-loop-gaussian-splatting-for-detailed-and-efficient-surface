#!/bin/bash
# Run the scaled MILo core reproduction.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

python method/milo_core/synthetic_milo.py \
  --output-dir "${MILO_OUTPUT_DIR:-outputs/milo_synthetic}" \
  --gaussians "${MILO_GAUSSIANS:-72}" \
  --target-points "${MILO_TARGET_POINTS:-1200}" \
  --steps "${MILO_STEPS:-180}" \
  --retriangulate-every "${MILO_RETRIANGULATE_EVERY:-40}" \
  --lr "${MILO_LR:-0.030}" \
  --sdf-lr "${MILO_SDF_LR:-0.025}" \
  --max-edge "${MILO_MAX_EDGE:-0.20}" \
  --depth-weight "${MILO_DEPTH_WEIGHT:-0.05}" \
  --erosion-weight "${MILO_EROSION_WEIGHT:-0.08}" \
  --straddle-weight "${MILO_STRADDLE_WEIGHT:-0.02}" \
  --offset-weight "${MILO_OFFSET_WEIGHT:-0.01}" \
  --depth-resolution "${MILO_DEPTH_RESOLUTION:-48}" \
  --seed "${MILO_SEED:-7}"
