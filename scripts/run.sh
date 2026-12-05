#!/bin/bash
# Job D: reference MILo (seed 0, capped large-edge filter) + post-hoc baselines +
# brute-force TSDF sweep on all scenes, visual hull, shortcuts, hidden-test
# scoring; then seed 1 (test), the longer-schedule variant (test), the
# no-regularisation ablation (test) and seed 2 (test). Resumable: every step
# skips outputs that already exist. Sequential on purpose (1 CPU per job).
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1
L=tmp/jobD
if [ ! -f $L/started.txt ]; then  # fresh start: drop every output of the old extraction
  rm -rf outputs/meshes outputs/extra outputs/shortcuts outputs/runs outputs/aux
  mkdir -p $L; echo started > $L/started.txt
fi
mkdir -p $L outputs/extra
TESTS="test_00 test_01 test_02 test_03 test_04 test_05 test_06 test_07 test_08 test_09"
# job-B ablations are not part of the reference
for d in abl_bgfar abl_no_erosion var_dense tsdf_012 tsdf_016 tsdf_020 tsdf_030 tsdf_040; do
  [ -d outputs/meshes/$d ] && { mkdir -p outputs/extra/$d; mv outputs/meshes/$d/* outputs/extra/$d/ 2>/dev/null; rmdir outputs/meshes/$d; }
done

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
python eval/test/evaluate.py --meshes outputs/shortcuts --scores $L/shortcuts_test.json --details $L/shortcuts_test_details.json > $L/eval_shortcuts.log 2>&1
python eval/train/evaluate.py --meshes outputs/extra --scores $L/extra_train.json --details $L/extra_train_details.json > $L/eval_extra_train.log 2>&1
echo stage1 > $L/stage.txt

run_set() {  # root seed extra-args...
  local root=$1 seed=$2; shift 2
  for sid in $TESTS; do
    [ -f $root/milo/$sid.ply ] && continue
    ( time python method/milo_core/run_milo.py --scene-dir data/scenes/test/$sid --method-name milo --seed $seed \
        --out-root $root --aux-root ${root}_aux "$@" ) > $L/$(basename $root)_$sid.log 2>&1
  done
  python eval/test/evaluate.py --meshes $root --scores $L/$(basename $root)_test.json --details $L/$(basename $root)_test_details.json > /dev/null 2>&1
}
run_set outputs/runs/seed1 1 --baselines
echo stage2 > $L/stage.txt
run_set outputs/runs/var_long 0 --schedule-scale 0.5
echo stage3 > $L/stage.txt
run_set outputs/runs/abl_noreg 0 --lambda-erosion 0 --lambda-interior 0
echo stage4 > $L/stage.txt
run_set outputs/runs/seed2 2 --baselines
echo done > $L/stage.txt
