#!/bin/bash
# Run the scaled MILo core reproduction.

set -e

cd /home/user

python method/milo_core/synthetic_milo.py \
  --output-dir outputs/milo_synthetic \
  --gaussians "${MILO_GAUSSIANS:-72}" \
  --target-points "${MILO_TARGET_POINTS:-1200}" \
  --steps "${MILO_STEPS:-160}" \
  --retriangulate-every "${MILO_RETRIANGULATE_EVERY:-40}" \
  --seed "${MILO_SEED:-7}"
