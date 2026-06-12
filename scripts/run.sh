#!/bin/bash
# Compute-node job: run the verified core reproduction.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

bash scripts/run_core.sh
