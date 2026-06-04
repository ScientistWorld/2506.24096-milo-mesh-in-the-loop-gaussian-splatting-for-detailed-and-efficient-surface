#!/bin/bash
# Compute-node smoke test for the official MILo implementation.

set -e

cd /home/user

export PYTHONPATH="/home/user/method/official_milo/milo:/home/user/method/official_milo/submodules/Depth-Anything-V2:/home/user${PYTHONPATH:+:${PYTHONPATH}}"

python method/official_milo_smoke.py --output outputs/official_milo_smoke/summary.json
