#!/bin/bash
# Job B2 (test node, diagnostic on TRAIN scenes only; resumes job B which was
# preempted): scenes and the milo/baseline/TSDF-sweep/visual-hull meshes of
# train_00/01 already exist. Runs the MILo ablations, shortcuts and scoring.
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
L=tmp/jobB
mkdir -p $L
echo "nproc $(nproc)" > $L/env2.txt
python -c "import torch; print(torch.cuda.device_count())" >> $L/env2.txt 2>&1

cat > $L/tasks.txt <<'EOF'
abl_bgfar train_00 --bg-far-depth
abl_bgfar train_01 --bg-far-depth
abl_no_erosion train_00 --lambda-erosion 0
abl_no_erosion train_01 --lambda-erosion 0
var_dense train_00 --dense
var_dense train_01 --dense
EOF
run_task() {
  local name=$1 scene=$2; shift 2
  [ -f outputs/meshes/$name/$scene.ply ] && return 0
  ( time python method/milo_core/run_milo.py --scene-dir data/scenes/train/$scene --method-name $name --seed 0 "$@" ) \
    > tmp/jobB/run_${name}_${scene}.log 2>&1
}
export -f run_task
export PYTHONPATH
xargs -P 3 -L 1 bash -c 'run_task "$@"' _ < $L/tasks.txt

python notes/hardening/make_shortcuts.py --scenes train_00 train_01 > $L/shortcuts.log 2>&1
python notes/hardening/score_unbudgeted.py --evaluator eval/train/evaluate.py --meshes outputs/meshes --out $L/unbudgeted_meshes.json > $L/unbudgeted_meshes.log 2>&1
python notes/hardening/score_unbudgeted.py --evaluator eval/train/evaluate.py --meshes outputs/shortcuts --out $L/unbudgeted_shortcuts.json > $L/unbudgeted_shortcuts.log 2>&1
python eval/train/evaluate.py --meshes outputs/shortcuts --scores $L/scores_shortcuts.json --details $L/details_shortcuts.json > $L/eval_shortcuts.log 2>&1
echo done > $L/finished.txt
