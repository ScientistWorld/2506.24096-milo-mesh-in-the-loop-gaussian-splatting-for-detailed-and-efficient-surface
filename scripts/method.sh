#!/bin/bash
# Reference reconstruction: MILo (seed 0) on every train and test scene. The
# same run also writes the post-hoc baselines (posthoc_delaunay, posthoc_tsdf),
# which share MILo's Gaussian training up to the start of the mesh-in-the-loop
# phase. Meshes go to outputs/meshes/<method>/<scene_id>.ply. Scenes that
# already have a reference mesh are skipped unless FORCE=1. No wall-clock limit
# anywhere: results do not depend on machine load.
set -e
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
for split in train test; do
  for scene in data/scenes/${split}/*/; do
    scene=${scene%/}
    sid=$(basename "$scene")
    if [ "${FORCE:-0}" != "1" ] && [ -f "outputs/meshes/milo/${sid}.ply" ] && [ -f "outputs/meshes/posthoc_tsdf/${sid}.ply" ]; then
      echo "skip ${sid}"; continue
    fi
    python method/milo_core/run_milo.py --scene-dir "$scene" --method-name milo --seed 0 --baselines "$@"
  done
done
