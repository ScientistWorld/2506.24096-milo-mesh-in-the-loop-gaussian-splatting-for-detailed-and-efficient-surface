#!/bin/bash
# Job A (test node): build scenes, time one full reference run with baselines,
# smoke-test both evaluators.
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p tmp/jobA
nvidia-smi > tmp/jobA/gpu.txt 2>&1
python -c "import torch, scipy, trimesh; print(torch.__version__, torch.cuda.get_device_name(0), scipy.__version__, trimesh.__version__)" > tmp/jobA/env.txt 2>&1
( time python data/build_train_scenes.py ) > tmp/jobA/build_train.log 2>&1
( time python eval/test/build_test_scenes.py ) > tmp/jobA/build_test.log 2>&1
( time python method/milo_core/run_milo.py --scene-dir data/scenes/train/train_00 --baselines --extra-tsdf 0.016:brute_tsdf_fine ) > tmp/jobA/run_train_00.log 2>&1
python eval/train/evaluate.py --scores tmp/jobA/scores_train.json --details tmp/jobA/details_train.json > tmp/jobA/eval_train.log 2>&1
( time timeout 1500 python method/milo_core/run_milo.py --scene-dir data/scenes/test/test_01 --baselines ) > tmp/jobA/run_test_01.log 2>&1
python eval/test/evaluate.py --scores tmp/jobA/scores_test.json --details tmp/jobA/details_test.json > tmp/jobA/eval_test.log 2>&1
echo done > tmp/jobA/finished.txt
