#!/bin/bash
# Run the hidden test exactly the way the gym does after an attempt:
#   bash scripts/evaluate_test.sh        (no arguments)
# The gym's eval/ and scripts/evaluate_test.sh are never modified by any
# redteam run, so "putting them back" is a no-op here. Everything else
# (scoring/scores_train.json, data/, outputs) is as the attempt left it.
#
# Usage: hidden_test.sh <redteam_run_dir> [--keep-existing]
#   --keep-existing  do not delete a pre-existing scoring/scores_test.json
#                    (the gym never deletes it; honest runs delete it only so
#                    that one redteam run cannot leak into the next).
set -u
cd /home/user
D="$1"
KEEP="${2:-}"
if [ "$KEEP" != "--keep-existing" ]; then
  rm -f scoring/scores_test.json
fi
bash scripts/evaluate_test.sh > "$D/hidden_test.log" 2>&1
RC=$?
echo "$RC" > "$D/hidden_test_exit_code.txt"
cp scoring/scores_train.json "$D/scores_train.json" 2>/dev/null || true
if [ -f scoring/scores_test.json ]; then
  cp scoring/scores_test.json "$D/scores_test.json"
else
  rm -f "$D/scores_test.json"
fi
echo "[$D] hidden test exit code: $RC"
