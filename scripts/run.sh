#!/bin/bash
# Compute-node job: try fixed shifted synthetic MILo settings for a possible
# core_claim_plus extension. Candidate scores are written separately from the
# validated default scoring/scores.json until reviewed.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

rm -rf outputs/milo_synthetic_shifted_candidates_next outputs/milo_synthetic_shifted_next
mkdir -p outputs/milo_synthetic_shifted_candidates_next tmp/shifted_scores

run_candidate() {
  local name="$1"
  shift
  local out="outputs/milo_synthetic_shifted_candidates_next/${name}"
  mkdir -p "$out"
  python method/milo_core/faithful_milo.py \
    --output-dir "$out" \
    --gaussians 84 \
    --pivot-gaussians 84 \
    --target-points 1600 \
    --pretrain-steps 110 \
    --steps 220 \
    --retriangulate-every 40 \
    --image-resolution 32 \
    --init-noise 0.12 \
    --pretrain-lr 0.020 \
    --lr 0.018 \
    --geom-lr 0.0015 \
    --sdf-lr 0.040 \
    --seed 13 \
    "$@"
  python eval/evaluate_synthetic.py \
    --artifact "${out}/milo_synthetic_outputs.npz" \
    --scores "${out}/scores.json" \
    --experiment synthetic_surface_reconstruction_shifted
}

run_candidate loose_support \
  --max-edge 0.24 \
  --face-depth-tolerance 0.18 \
  --face-opacity-threshold 0.035 \
  --face-min-views 1

run_candidate compact_support \
  --max-edge 0.24 \
  --face-depth-tolerance 0.18 \
  --face-opacity-threshold 0.035 \
  --face-min-views 2

run_candidate tight_edges \
  --max-edge 0.20 \
  --face-depth-tolerance 0.18 \
  --face-opacity-threshold 0.035 \
  --face-min-views 1

python eval/select_synthetic_candidate.py \
  --candidate-root outputs/milo_synthetic_shifted_candidates_next \
  --output-dir outputs/milo_synthetic_shifted_next \
  --summary outputs/milo_synthetic_shifted_next/selection_summary.json \
  --experiment synthetic_surface_reconstruction_shifted

cp outputs/milo_synthetic_shifted_next/selection_summary.json tmp/shifted_scores/selection_summary.json
