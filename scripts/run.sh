#!/bin/bash
# Job F (final; resumed after a worker-node loss): reference MILo (seed 0) +
# post-hoc baselines + brute-force TSDF sweep on all 14 scenes, visual hull,
# shortcuts, hidden-test scoring; then, on the test scenes: seed 1, the
# long-schedule variant (better candidate), the official reset schedule
# (weaker candidate), seed 2, the dense model and a short schedule. Resumable: every step skips outputs that already exist.
# Sequential on purpose (one CPU per job); no wall-clock limit anywhere.
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1
L=tmp/jobF
if [ ! -f $L/started.txt ]; then  # fresh start: drop every output of older method versions
  rm -rf outputs/meshes outputs/extra outputs/shortcuts outputs/runs outputs/runs_aux outputs/aux outputs/diag outputs/diag_aux
  mkdir -p $L; echo started > $L/started.txt
fi
mkdir -p $L outputs/extra
TESTS="test_00 test_01 test_02 test_03 test_04 test_05 test_06 test_07 test_08 test_09"

ref() {  # scene split
  local sid=$1 split=$2
  [ -f outputs/meshes/milo/$sid.ply ] && [ -f outputs/meshes/posthoc_tsdf/$sid.ply ] && return 0
  ( time python method/milo_core/run_milo.py --scene-dir data/scenes/$split/$sid --method-name milo --seed 0 \
      --baselines --extra-tsdf 0.012:tsdf_012,0.016:tsdf_016,0.02:tsdf_020 --fused-extra milo_fused ) > $L/ref_$sid.log 2>&1
  for d in tsdf_012 tsdf_016 tsdf_020 milo_fused; do
    [ -f outputs/meshes/$d/$sid.ply ] && { mkdir -p outputs/extra/$d; mv outputs/meshes/$d/$sid.ply outputs/extra/$d/; }
  done
}
for sid in train_00 train_01 train_02 train_03; do ref $sid train; done
for sid in $TESTS; do ref $sid test; done
for d in tsdf_012 tsdf_016 tsdf_020 milo_fused; do rmdir outputs/meshes/$d 2>/dev/null; done
[ -f outputs/meshes/visual_hull/train_03.ply ] || python baseline/visual_hull.py --split train > $L/visual_hull_train.log 2>&1
[ -f outputs/meshes/visual_hull/test_09.ply ] || python baseline/visual_hull.py --split test > $L/visual_hull_test.log 2>&1

# shortcuts from the reference's own outputs (test scenes)
ln -sfn ../extra/tsdf_012 outputs/meshes/tsdf_012
python notes/hardening/make_shortcuts.py --scenes $TESTS --out-root outputs/shortcuts > $L/shortcuts.log 2>&1
rm -f outputs/meshes/tsdf_012

# scoring: reference + baselines through the gym's own scripts
bash scripts/evaluate_test.sh > $L/eval_test.log 2>&1
bash scripts/evaluate_train.sh > $L/eval_train.log 2>&1
bash scripts/evaluate.sh > $L/eval_scores.log 2>&1
python eval/test/evaluate.py --meshes outputs/meshes --scores $L/ref_test.json --details $L/ref_test_details.json > /dev/null 2>&1
python eval/train/evaluate.py --meshes outputs/meshes --scores $L/ref_train.json --details $L/ref_train_details.json > /dev/null 2>&1
python eval/test/evaluate.py --meshes outputs/extra --scores $L/extra_test.json --details $L/extra_test_details.json > $L/eval_extra.log 2>&1
python eval/train/evaluate.py --meshes outputs/extra --scores $L/extra_train.json --details $L/extra_train_details.json > $L/eval_extra_train.log 2>&1
python eval/test/evaluate.py --meshes outputs/shortcuts --scores $L/shortcuts_test.json --details $L/shortcuts_test_details.json > $L/eval_shortcuts.log 2>&1
echo stage1 > $L/stage.txt

run_set() {  # name seed extra-args...   (test scenes; meshes under outputs/runs/<name>/)
  local name=$1 seed=$2; shift 2
  local root=outputs/runs/$name
  for sid in $TESTS; do
    [ -f $root/milo/$sid.ply ] && continue
    ( time python method/milo_core/run_milo.py --scene-dir data/scenes/test/$sid --method-name milo --seed $seed \
        --out-root $root --aux-root outputs/runs_aux/$name "$@" ) > $L/${name}_$sid.log 2>&1
  done
  python eval/test/evaluate.py --meshes $root --scores $L/${name}_test.json --details $L/${name}_test_details.json > /dev/null 2>&1
  echo $name >> $L/stage.txt
}
run_set seed1 1 --baselines
run_set var_long 0 --schedule-scale 0.5
run_set abl_official_reset 0 --official-reset-stop
run_set seed2 2 --baselines
run_set var_dense 0 --dense
run_set var_short 0 --schedule-scale 0.125
echo done >> $L/stage.txt
