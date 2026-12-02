#!/bin/bash
# Rebuild the benchmark scenes from ModelNet40 (needs scripts/download.sh and a GPU
# for speed). The committed data/scenes/ already contains the result.
set -e
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
python data/build_train_scenes.py
if [ -f eval/test/build_test_scenes.py ]; then
  python eval/test/build_test_scenes.py
fi
