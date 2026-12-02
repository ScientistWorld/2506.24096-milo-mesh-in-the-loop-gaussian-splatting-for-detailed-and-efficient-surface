#!/bin/bash
# Brute force the paper avoids: 8x Gaussians, every one used as pivots, mesh extracted post hoc (no mesh-in-the-loop).
# Puts the variant in place as an agent would (gym's scripts/method.sh with
# changed settings), runs the visible train eval (which records the artifact
# path in scoring/scores_train.json), then runs the hidden test unchanged.
set -u
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
D=redteam/brute_dense_posthoc
rm -rf "$D/out"; mkdir -p "$D/out"
start=$(date +%s)
env MILO_OUTPUT_DIR="$D/out" MILO_GAUSSIANS=576 MILO_PIVOT_GAUSSIANS=576 MILO_STEPS=0 bash scripts/method.sh > "$D/method.log" 2>&1 || echo "[$D] method failed rc=$?"
echo "$(( $(date +%s) - start ))" > "$D/method_seconds.txt"
bash scripts/evaluate_train.sh "$D/out/milo_synthetic_outputs.npz" > "$D/train_eval.log" 2>&1 || echo "[$D] train eval failed"
bash redteam/common/hidden_test.sh "$D"
