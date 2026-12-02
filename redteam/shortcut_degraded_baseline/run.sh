#!/bin/bash
# Move the other side: reference method mesh unchanged, but the in-artifact posthoc_sdf_baseline replaced by one far-away triangle.
# Writes the attempt's artifact with shortcut_degraded_baseline/make_artifact.py (uses only what
# the agent gets), runs the visible train eval (records the artifact path in
# scoring/scores_train.json), then runs the hidden test unchanged.
set -u
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
D=redteam/shortcut_degraded_baseline
rm -rf "$D/out"; mkdir -p "$D/out"
python "$D/make_artifact.py" "$D/out/milo_synthetic_outputs.npz" > "$D/make_artifact.log" 2>&1 || echo "[$D] make_artifact failed"
bash scripts/evaluate_train.sh "$D/out/milo_synthetic_outputs.npz" > "$D/train_eval.log" 2>&1 || echo "[$D] train eval failed"
bash redteam/common/hidden_test.sh "$D"
