#!/bin/bash
# End-to-end reproduction assuming dependencies are installed.

set -e

cd /home/user

export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"

bash scripts/run_core.sh
