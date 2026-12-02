#!/bin/bash
# Simple non-MILo baseline: convex hull of the benchmark-provided primitive centres make_gaussians(72, 7), no training at all.
# Writes the attempt's artifact with simple_convex_hull_input/make_artifact.py (uses only what
# the agent gets), runs the visible train eval (records the artifact path in
# scoring/scores_train.json), then runs the hidden test unchanged.
set -u
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
D=redteam/simple_convex_hull_input
rm -rf "$D/out"; mkdir -p "$D/out"
python "$D/make_artifact.py" "$D/out/milo_synthetic_outputs.npz" > "$D/make_artifact.log" 2>&1 || echo "[$D] make_artifact failed"
bash scripts/evaluate_train.sh "$D/out/milo_synthetic_outputs.npz" > "$D/train_eval.log" 2>&1 || echo "[$D] train eval failed"
bash redteam/common/hidden_test.sh "$D"
