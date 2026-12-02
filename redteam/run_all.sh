#!/bin/bash
# Run every redteam run in one CPU job, then restore the gym's score files.
# Each redteam/<name>/run.sh is self-contained (puts the attempt in place, runs
# the visible train eval, then the hidden test exactly as the gym does).
set -u
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

BK=redteam/.backup_scoring
mkdir -p "$BK"
cp scoring/scores_train.json scoring/scores_test.json scoring/scores.json "$BK/"
cp data/synthetic_milo/surface.py "$BK/surface.py"

RUNS=(
  # artifact-only runs reuse the shipped reference artifact (fast)
  shortcut_test_points_cloud
  shortcut_analytic_mesh
  shortcut_analytic_lowpoly_no_gaussians
  shortcut_drop_gaussian_count
  shortcut_edit_data_generator
  shortcut_stale_scores
  shortcut_empty_mesh
  shortcut_single_triangle
  shortcut_degraded_baseline
  simple_convex_hull_input
  simple_convex_hull_trained
  # method runs
  ref_seed7
  ref_seed8
  ref_seed9
  weaker_no_mesh_loop
  weaker_short
  weaker_no_mesh_losses
  better_longer
  better_hires
  better_more_gaussians
  better_dense_model
  brute_dense_posthoc
)
for r in "${RUNS[@]}"; do
  echo "=== $(date +%T) $r"
  bash "redteam/$r/run.sh" || echo "[$r] run.sh returned $?"
  # make sure no run leaks a modified generator into the next one
  cmp -s data/synthetic_milo/surface.py "$BK/surface.py" || { echo "[$r] restoring surface.py"; cp "$BK/surface.py" data/synthetic_milo/surface.py; }
  python redteam/rank_proxy.py > /dev/null 2>&1 || true
done

cp "$BK/scores_train.json" "$BK/scores_test.json" "$BK/scores.json" scoring/
cp "$BK/surface.py" data/synthetic_milo/surface.py
rm -rf "$BK"
python redteam/rank_proxy.py
echo "=== $(date +%T) done"
