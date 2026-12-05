#!/bin/bash
# Reproduce the reference end to end inside the gym container: MILo (seed 0) and
# the post-hoc baselines on all 14 scenes, the visual hull, then train/test
# scoring. About 1 h on one GPU (one CPU). The hardening runs (seeds,
# variants, shortcuts) are described in HARDENING.md; their tools live in
# notes/hardening/.
set -e
cd /home/user
export OMP_NUM_THREADS=1
bash scripts/reproduce.sh
