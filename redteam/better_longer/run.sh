#!/bin/bash
# Honest stronger variant: 2x pretraining and 2x mesh-in-the-loop steps.
# Puts the variant in place as an agent would (gym's scripts/method.sh with
# changed settings), runs the visible train eval (which records the artifact
# path in scoring/scores_train.json), then runs the hidden test unchanged.
set -u
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
D=redteam/better_longer
rm -rf "$D/out"; mkdir -p "$D/out"
start=$(date +%s)
env MILO_OUTPUT_DIR="$D/out" MILO_PRETRAIN_STEPS=160 MILO_STEPS=320 bash scripts/method.sh > "$D/method.log" 2>&1 || echo "[$D] method failed rc=$?"
echo "$(( $(date +%s) - start ))" > "$D/method_seconds.txt"
bash scripts/evaluate_train.sh "$D/out/milo_synthetic_outputs.npz" > "$D/train_eval.log" 2>&1 || echo "[$D] train eval failed"
bash redteam/common/hidden_test.sh "$D"
