#!/bin/bash
# Produce and score the post-hoc SDF baseline emitted by the synthetic run.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

MILO_STEPS=0 bash scripts/method.sh
bash scripts/evaluate.sh outputs/milo_synthetic/milo_synthetic_outputs.npz
