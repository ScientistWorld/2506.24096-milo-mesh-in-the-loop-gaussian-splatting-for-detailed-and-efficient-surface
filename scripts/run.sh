#!/bin/bash
# Compute-node reproduction for the scaled MILo core benchmark.

set -e

cd /home/user

export MILO_STEPS="${MILO_STEPS:-180}"
export MILO_GAUSSIANS="${MILO_GAUSSIANS:-72}"
export MILO_TARGET_POINTS="${MILO_TARGET_POINTS:-1200}"

run_candidate() {
  local root="$1"
  local experiment="$2"
  local name="$3"
  local seed="$4"
  local gaussians="$5"
  local target_points="$6"
  local lr="$7"
  local steps="$8"
  local surface_weight="$9"
  local offset_weight="${10}"
  local max_edge="${11}"
  local out="${root}/${name}"
  python method/milo_core/synthetic_milo.py \
    --output-dir "${out}" \
    --gaussians "${gaussians}" \
    --target-points "${target_points}" \
    --steps "${steps}" \
    --retriangulate-every "${MILO_RETRIANGULATE_EVERY:-40}" \
    --lr "${lr}" \
    --max-edge "${max_edge}" \
    --sdf-surface-weight "${surface_weight}" \
    --erosion-weight "${MILO_EROSION_WEIGHT:-0.08}" \
    --offset-weight "${offset_weight}" \
    --seed "${seed}"
  python eval/evaluate_synthetic.py \
    --artifact "${out}/milo_synthetic_outputs.npz" \
    --scores "${out}/scores.json" \
    --experiment "${experiment}"
}

rm -rf outputs/milo_synthetic_candidates outputs/milo_synthetic_shifted_candidates
mkdir -p outputs/milo_synthetic_candidates outputs/milo_synthetic_shifted_candidates

run_candidate "outputs/milo_synthetic_candidates" "synthetic_surface_reconstruction" "paper_scaled_default" "${MILO_SEED:-7}" "${MILO_GAUSSIANS}" "${MILO_TARGET_POINTS}" "0.035" "160" "0.70" "0.01" "0.24"
run_candidate "outputs/milo_synthetic_candidates" "synthetic_surface_reconstruction" "regularized_default" "${MILO_SEED:-7}" "${MILO_GAUSSIANS}" "${MILO_TARGET_POINTS}" "0.035" "160" "1.35" "0.03" "0.24"
run_candidate "outputs/milo_synthetic_candidates" "synthetic_surface_reconstruction" "low_lr_surface" "${MILO_SEED:-7}" "${MILO_GAUSSIANS}" "${MILO_TARGET_POINTS}" "0.020" "220" "0.90" "0.02" "0.24"
run_candidate "outputs/milo_synthetic_candidates" "synthetic_surface_reconstruction" "tight_edges" "${MILO_SEED:-7}" "${MILO_GAUSSIANS}" "${MILO_TARGET_POINTS}" "0.030" "180" "0.70" "0.01" "0.20"
run_candidate "outputs/milo_synthetic_candidates" "synthetic_surface_reconstruction" "longer_default" "${MILO_SEED:-7}" "${MILO_GAUSSIANS}" "${MILO_TARGET_POINTS}" "0.025" "260" "0.70" "0.015" "0.24"

SHIFTED_SEED="${MILO_SHIFTED_SEED:-13}"
SHIFTED_GAUSSIANS="${MILO_SHIFTED_GAUSSIANS:-84}"
SHIFTED_TARGET_POINTS="${MILO_SHIFTED_TARGET_POINTS:-1400}"

run_candidate "outputs/milo_synthetic_shifted_candidates" "synthetic_surface_reconstruction_shifted" "shifted_default" "${SHIFTED_SEED}" "${SHIFTED_GAUSSIANS}" "${SHIFTED_TARGET_POINTS}" "0.030" "180" "0.70" "0.01" "0.22"
run_candidate "outputs/milo_synthetic_shifted_candidates" "synthetic_surface_reconstruction_shifted" "shifted_low_lr" "${SHIFTED_SEED}" "${SHIFTED_GAUSSIANS}" "${SHIFTED_TARGET_POINTS}" "0.020" "240" "0.90" "0.02" "0.22"
run_candidate "outputs/milo_synthetic_shifted_candidates" "synthetic_surface_reconstruction_shifted" "shifted_tight_edges" "${SHIFTED_SEED}" "${SHIFTED_GAUSSIANS}" "${SHIFTED_TARGET_POINTS}" "0.030" "200" "0.70" "0.01" "0.19"

python eval/select_synthetic_candidate.py \
  --candidate-root outputs/milo_synthetic_candidates \
  --output-dir outputs/milo_synthetic \
  --summary outputs/milo_synthetic/selection_summary.json \
  --experiment synthetic_surface_reconstruction
python eval/select_synthetic_candidate.py \
  --candidate-root outputs/milo_synthetic_shifted_candidates \
  --output-dir outputs/milo_synthetic_shifted \
  --summary outputs/milo_synthetic_shifted/selection_summary.json \
  --experiment synthetic_surface_reconstruction_shifted

bash scripts/evaluate.sh outputs/milo_synthetic/milo_synthetic_outputs.npz synthetic_surface_reconstruction
bash scripts/evaluate.sh outputs/milo_synthetic_shifted/milo_synthetic_outputs.npz synthetic_surface_reconstruction_shifted --merge
python validate.py --compare
