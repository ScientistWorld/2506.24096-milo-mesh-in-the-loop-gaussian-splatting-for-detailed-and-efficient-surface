#!/bin/bash
# End-to-end reproduction assuming dependencies are installed.

set -e

cd /home/user

bash scripts/method.sh
bash scripts/evaluate.sh outputs/milo_synthetic/milo_synthetic_outputs.npz
python validate.py --compare
