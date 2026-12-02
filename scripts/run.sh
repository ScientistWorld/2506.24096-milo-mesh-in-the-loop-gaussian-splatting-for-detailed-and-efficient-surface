#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam/<name>/run.sh in one CPU job.
# Restored from git when the audit finishes.
set -e
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
bash redteam/run_all.sh 2>&1 | tee redteam/run_all.log
