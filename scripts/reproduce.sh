#!/bin/bash
# End-to-end reproduction of the reference (assumes the container is built and
# scripts/download.sh has run). Scenes are committed; rebuild them with
# scripts/build_scenes.sh only if needed.
set -e
cd /home/user
bash scripts/baseline.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
