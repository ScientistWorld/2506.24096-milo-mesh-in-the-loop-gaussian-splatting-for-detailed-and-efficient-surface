#!/bin/bash
# End-to-end reproduction of the reference (assumes the container is built).
set -e
cd /home/user
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
