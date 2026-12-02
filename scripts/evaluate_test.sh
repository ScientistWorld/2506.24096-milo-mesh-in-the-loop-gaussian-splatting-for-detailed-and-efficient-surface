#!/bin/bash
# Hidden-test evaluation: scores every method directory under outputs/meshes/
# on the held-out test scenes and writes scoring/scores_test.json. Takes no
# arguments. Any pre-existing scores file is deleted first, so a crashed run
# never leaves a stale or hand-written file behind.
set -e
cd /home/user
rm -f scoring/scores_test.json
python eval/test/evaluate.py --scores scoring/scores_test.json
