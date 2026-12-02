#!/bin/bash
# Baselines. The post-hoc baselines (posthoc_delaunay, posthoc_tsdf) are
# produced by the reference run itself (they share its Gaussian optimisation
# until the mesh-in-the-loop phase starts), so this runs scripts/method.sh and
# then the silhouette visual hull (a simple, optimisation-free baseline).
set -e
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
bash scripts/method.sh "$@"
python baseline/visual_hull.py --split train
python baseline/visual_hull.py --split test
