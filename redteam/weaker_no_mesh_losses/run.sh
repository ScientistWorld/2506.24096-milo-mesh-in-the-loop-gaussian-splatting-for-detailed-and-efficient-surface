#!/bin/bash
# Honest weaker variant (ablation of the key idea): same settings as
# scripts/method.sh, but the mesh image loss and mesh/Gaussian consistency loss
# are removed from the gradient (--mesh-weight 0 --consistency-weight 0).
set -u
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
D=redteam/weaker_no_mesh_losses
rm -rf "$D/out"; mkdir -p "$D/out"
start=$(date +%s)
python method/milo_core/faithful_milo.py --output-dir "$D/out" \
  --gaussians 72 --pivot-gaussians 72 --target-points 1600 --pretrain-steps 80 --steps 160 \
  --retriangulate-every 40 --image-resolution 32 --init-noise 0.12 --pretrain-lr 0.020 --lr 0.018 \
  --geom-lr 0.0015 --sdf-lr 0.040 --max-edge 0.28 --face-depth-tolerance 0.16 \
  --face-opacity-threshold 0.04 --face-min-views 2 --seed 7 \
  --mesh-weight 0 --consistency-weight 0 > "$D/method.log" 2>&1 || echo "[$D] method failed"
echo "$(( $(date +%s) - start ))" > "$D/method_seconds.txt"
bash scripts/evaluate_train.sh "$D/out/milo_synthetic_outputs.npz" > "$D/train_eval.log" 2>&1 || echo "[$D] train eval failed"
bash redteam/common/hidden_test.sh "$D"
