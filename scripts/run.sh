#!/bin/bash
# Job B (test node, diagnostic on TRAIN scenes only): rebuild all scenes with
# private warps, MILo ablations, TSDF resolution sweep, visual hull, shortcuts.
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
L=tmp/jobB
mkdir -p $L
echo "nproc $(nproc)" > $L/env.txt
nvidia-smi -L >> $L/env.txt 2>&1

# 1. scenes (train visible, test inputs visible / test GT in eval/test/gt)
rm -rf data/scenes/train data/scenes/test eval/test/gt
( time python data/build_train_scenes.py ) > $L/build_train.log 2>&1
( time python eval/test/build_test_scenes.py ) > $L/build_test.log 2>&1
rm -rf outputs/meshes outputs/aux outputs/shortcuts

run() {  # name scene extra-args...
  local name=$1 scene=$2; shift 2
  ( time python method/milo_core/run_milo.py --scene-dir data/scenes/train/$scene --method-name $name --seed 0 "$@" ) \
    > $L/run_${name}_${scene}.log 2>&1
}
for scene in train_00 train_01; do
  run milo $scene --baselines --extra-tsdf 0.012:tsdf_012,0.016:tsdf_016,0.02:tsdf_020,0.03:tsdf_030,0.04:tsdf_040
done
python baseline/visual_hull.py --split train > $L/visual_hull.log 2>&1
for scene in train_00 train_01; do
  run abl_bgfar $scene --bg-far-depth
  run abl_no_erosion $scene --lambda-erosion 0
done
python notes/hardening/make_shortcuts.py --scenes train_00 train_01 > $L/shortcuts.log 2>&1
python notes/hardening/score_unbudgeted.py --evaluator eval/train/evaluate.py --meshes outputs/meshes --out $L/unbudgeted_meshes.json > $L/unbudgeted_meshes.log 2>&1
python notes/hardening/score_unbudgeted.py --evaluator eval/train/evaluate.py --meshes outputs/shortcuts --out $L/unbudgeted_shortcuts.json > $L/unbudgeted_shortcuts.log 2>&1
python eval/train/evaluate.py --meshes outputs/shortcuts --scores $L/scores_shortcuts.json --details $L/details_shortcuts.json > $L/eval_shortcuts.log 2>&1
for scene in train_00 train_01; do
  run var_dense $scene --dense
done
python notes/hardening/score_unbudgeted.py --evaluator eval/train/evaluate.py --meshes outputs/meshes --out $L/unbudgeted_meshes.json > $L/unbudgeted_meshes.log 2>&1
echo done > $L/finished.txt
