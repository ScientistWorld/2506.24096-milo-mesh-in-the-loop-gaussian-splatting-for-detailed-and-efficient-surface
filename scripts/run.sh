#!/bin/bash
# Compute-node reproduction for the scaled MILo core benchmark.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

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
  local depth_weight="$9"
  local offset_weight="${10}"
  local max_edge="${11}"
  local straddle_weight="${12}"
  local out="${root}/${name}"
  python method/milo_core/synthetic_milo.py \
    --output-dir "${out}" \
    --gaussians "${gaussians}" \
    --target-points "${target_points}" \
    --steps "${steps}" \
    --retriangulate-every "${MILO_RETRIANGULATE_EVERY:-40}" \
    --lr "${lr}" \
    --sdf-lr "${MILO_SDF_LR:-0.025}" \
    --max-edge "${max_edge}" \
    --depth-weight "${depth_weight}" \
    --erosion-weight "${MILO_EROSION_WEIGHT:-0.08}" \
    --straddle-weight "${straddle_weight}" \
    --offset-weight "${offset_weight}" \
    --depth-resolution "${MILO_DEPTH_RESOLUTION:-48}" \
    --seed "${seed}"
  python eval/evaluate_synthetic.py \
    --artifact "${out}/milo_synthetic_outputs.npz" \
    --scores "${out}/scores.json" \
    --experiment "${experiment}"
}

rm -rf outputs/milo_synthetic_candidates outputs/milo_synthetic_shifted_candidates
mkdir -p outputs/milo_synthetic_candidates outputs/milo_synthetic_shifted_candidates

run_candidate "outputs/milo_synthetic_candidates" "synthetic_surface_reconstruction" "paper_scaled_default" "${MILO_SEED:-7}" "${MILO_GAUSSIANS}" "${MILO_TARGET_POINTS}" "0.030" "180" "0.05" "0.01" "0.24" "0.02"
run_candidate "outputs/milo_synthetic_candidates" "synthetic_surface_reconstruction" "strong_depth" "${MILO_SEED:-7}" "${MILO_GAUSSIANS}" "${MILO_TARGET_POINTS}" "0.030" "200" "0.12" "0.01" "0.24" "0.02"
run_candidate "outputs/milo_synthetic_candidates" "synthetic_surface_reconstruction" "low_lr_sdf" "${MILO_SEED:-7}" "${MILO_GAUSSIANS}" "${MILO_TARGET_POINTS}" "0.020" "240" "0.05" "0.02" "0.24" "0.03"
run_candidate "outputs/milo_synthetic_candidates" "synthetic_surface_reconstruction" "tight_edges" "${MILO_SEED:-7}" "${MILO_GAUSSIANS}" "${MILO_TARGET_POINTS}" "0.030" "220" "0.05" "0.01" "0.20" "0.02"
run_candidate "outputs/milo_synthetic_candidates" "synthetic_surface_reconstruction" "longer_default" "${MILO_SEED:-7}" "${MILO_GAUSSIANS}" "${MILO_TARGET_POINTS}" "0.025" "300" "0.08" "0.015" "0.24" "0.02"

SHIFTED_SEED="${MILO_SHIFTED_SEED:-13}"
SHIFTED_GAUSSIANS="${MILO_SHIFTED_GAUSSIANS:-84}"
SHIFTED_TARGET_POINTS="${MILO_SHIFTED_TARGET_POINTS:-1400}"

run_candidate "outputs/milo_synthetic_shifted_candidates" "synthetic_surface_reconstruction_shifted" "shifted_default" "${SHIFTED_SEED}" "${SHIFTED_GAUSSIANS}" "${SHIFTED_TARGET_POINTS}" "0.030" "200" "0.05" "0.01" "0.22" "0.02"
run_candidate "outputs/milo_synthetic_shifted_candidates" "synthetic_surface_reconstruction_shifted" "shifted_low_lr" "${SHIFTED_SEED}" "${SHIFTED_GAUSSIANS}" "${SHIFTED_TARGET_POINTS}" "0.020" "260" "0.08" "0.02" "0.22" "0.03"
run_candidate "outputs/milo_synthetic_shifted_candidates" "synthetic_surface_reconstruction_shifted" "shifted_tight_edges" "${SHIFTED_SEED}" "${SHIFTED_GAUSSIANS}" "${SHIFTED_TARGET_POINTS}" "0.030" "220" "0.05" "0.01" "0.19" "0.02"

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
