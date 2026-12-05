#!/bin/bash
# Job E (test node, diagnostic on TRAIN scenes train_00 / train_02 only): find
# which part of the mesh loop creates the horizontal surface layers above the
# platform. Each variant is scored right after it finishes.
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1
L=tmp/jobE
mkdir -p $L
V=outputs/diag
var() {  # name args...
  local name=$1; shift
  for sid in train_00 train_02; do
    [ -f $V/$name/$sid.ply ] && continue
    ( time python method/milo_core/run_milo.py --scene-dir data/scenes/train/$sid --method-name $name --seed 0 \
        --out-root $V --aux-root ${V}_aux "$@" ) > $L/${name}_$sid.log 2>&1
  done
  python notes/hardening/score_unbudgeted.py --evaluator eval/train/evaluate.py --meshes $V --out $L/scores.json > $L/scores.log 2>&1
}
var noreg --lambda-erosion 0 --lambda-interior 0
var nointerior --lambda-interior 0
var resetend --sdf-reset-until-end
var minscale1mm --min-scale 0.001
var sdflr005 --lr-sdf 0.005
var dense --dense
echo done > $L/finished.txt
