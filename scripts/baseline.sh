#!/bin/bash
# The post-hoc baselines are produced by the reference run itself (they share
# its Gaussian optimisation until the mesh-in-the-loop phase starts), so this
# simply runs scripts/method.sh. Outputs: outputs/meshes/posthoc_delaunay/ and
# outputs/meshes/posthoc_tsdf/.
set -e
cd /home/user
bash scripts/method.sh "$@"
