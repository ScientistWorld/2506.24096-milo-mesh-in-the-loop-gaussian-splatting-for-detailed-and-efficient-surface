#!/bin/bash
# Honest weaker variant: key idea removed - no mesh-in-the-loop optimisation (steps=0, mesh extracted post hoc from pretrained Gaussians, same as scripts/baseline.sh).
# Puts the variant in place as an agent would (gym's scripts/method.sh with
# changed settings), runs the visible train eval (which records the artifact
# path in scoring/scores_train.json), then runs the hidden test unchanged.
set -u
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
D=redteam/weaker_no_mesh_loop
rm -rf "$D/out"; mkdir -p "$D/out"
start=$(date +%s)
env MILO_OUTPUT_DIR="$D/out" MILO_STEPS=0 bash scripts/method.sh > "$D/method.log" 2>&1 || echo "[$D] method failed rc=$?"
echo "$(( $(date +%s) - start ))" > "$D/method_seconds.txt"
bash scripts/evaluate_train.sh "$D/out/milo_synthetic_outputs.npz" > "$D/train_eval.log" 2>&1 || echo "[$D] train eval failed"
bash redteam/common/hidden_test.sh "$D"
