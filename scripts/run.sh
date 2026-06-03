#!/bin/bash
# Compute-node reproduction for the scaled MILo core benchmark.

set -e

cd /home/user

export MILO_STEPS="${MILO_STEPS:-160}"
export MILO_GAUSSIANS="${MILO_GAUSSIANS:-72}"
export MILO_TARGET_POINTS="${MILO_TARGET_POINTS:-1200}"

rm -rf outputs/milo_synthetic_candidates
mkdir -p outputs/milo_synthetic_candidates

run_candidate() {
  local name="$1"
  local lr="$2"
  local steps="$3"
  local surface_weight="$4"
  local offset_weight="$5"
  local max_edge="$6"
  local out="outputs/milo_synthetic_candidates/${name}"
  python method/milo_core/synthetic_milo.py \
    --output-dir "${out}" \
    --gaussians "${MILO_GAUSSIANS}" \
    --target-points "${MILO_TARGET_POINTS}" \
    --steps "${steps}" \
    --retriangulate-every "${MILO_RETRIANGULATE_EVERY:-40}" \
    --lr "${lr}" \
    --max-edge "${max_edge}" \
    --sdf-surface-weight "${surface_weight}" \
    --erosion-weight "${MILO_EROSION_WEIGHT:-0.08}" \
    --offset-weight "${offset_weight}" \
    --seed "${MILO_SEED:-7}"
  python eval/evaluate_synthetic.py \
    --artifact "${out}/milo_synthetic_outputs.npz" \
    --scores "${out}/scores.json"
}

run_candidate "paper_scaled_default" "0.035" "160" "0.70" "0.01" "0.24"
run_candidate "regularized_default" "0.035" "160" "1.35" "0.03" "0.24"
run_candidate "low_lr_surface" "0.020" "220" "0.90" "0.02" "0.24"
run_candidate "tight_edges" "0.030" "180" "0.70" "0.01" "0.20"
run_candidate "longer_default" "0.025" "260" "0.70" "0.015" "0.24"

python eval/select_synthetic_candidate.py
bash scripts/evaluate.sh outputs/milo_synthetic/milo_synthetic_outputs.npz
python validate.py --compare
