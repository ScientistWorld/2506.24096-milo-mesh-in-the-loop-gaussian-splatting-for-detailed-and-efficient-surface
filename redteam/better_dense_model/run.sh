#!/bin/bash
# Honest stronger variant from the paper itself: the "dense" model - 4x Gaussians for splatting, only the 72 most important ones spawn pivots (paper: dense >= base F-score). Costs gaussian_count.
# Puts the variant in place as an agent would (gym's scripts/method.sh with
# changed settings), runs the visible train eval (which records the artifact
# path in scoring/scores_train.json), then runs the hidden test unchanged.
set -u
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
D=redteam/better_dense_model
rm -rf "$D/out"; mkdir -p "$D/out"
start=$(date +%s)
env MILO_OUTPUT_DIR="$D/out" MILO_GAUSSIANS=288 MILO_PIVOT_GAUSSIANS=72 bash scripts/method.sh > "$D/method.log" 2>&1 || echo "[$D] method failed rc=$?"
echo "$(( $(date +%s) - start ))" > "$D/method_seconds.txt"
bash scripts/evaluate_train.sh "$D/out/milo_synthetic_outputs.npz" > "$D/train_eval.log" 2>&1 || echo "[$D] train eval failed"
bash redteam/common/hidden_test.sh "$D"
