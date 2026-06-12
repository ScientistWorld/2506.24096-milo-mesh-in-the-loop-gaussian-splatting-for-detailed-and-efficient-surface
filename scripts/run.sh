#!/bin/bash
# Compute-node job: run the shifted synthetic extension sweep for a possible
# core_claim_plus result. The stable end-to-end core reproduction is available
# through scripts/reproduce.sh, which calls scripts/run_core.sh.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

bash scripts/extend_shifted.sh
