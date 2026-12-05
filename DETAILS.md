# MILo gym: multi-view surface reconstruction under a mesh budget

Paper: *MILo: Mesh-In-the-Loop Gaussian Splatting for Detailed and Efficient
Surface Reconstruction* (arXiv 2506.24096), in `paper/`.

## Task
Reconstruct one triangle mesh per scene from 40 calibrated 128 x 128 RGB views
(`data/scenes/<split>/<id>/`). Each scene shows a warped ModelNet40 object on a
textured platform. The splits are 4 training scenes (ground truth visible) and
10 test scenes (images visible, ground truth only in `eval/test/gt/`). See
`briefing/problem.md` and `briefing/evaluation.md`.

## Layout
- `data/scene_lib.py`, `data/build_train_scenes.py`: scene renderer and
  training-scene builder.
- `data/scenes/`: committed inputs (train and test) plus training ground truth.
- `eval/train/evaluate.py`, `eval/test/evaluate.py`: independent evaluators.
  They score every `outputs/meshes/<method>/` directory with visible-surface
  F-scores, Chamfer and thin recall, under a 30k-vertex budget.
- `eval/test/build_test_scenes.py`, `eval/test/scene_config.json`,
  `eval/test/gt/`: the hidden test recipe and ground truth.
- `method/milo_core/`: reference MILo (pure PyTorch). `method/official_milo/`
  holds the upstream code, kept for reference and not used.
- `baseline/visual_hull.py`: the silhouette baseline. The post-hoc baselines
  come out of the reference run (`--baselines`).
- `notes/hardening/`: the hardening tools (shortcut generator, unbudgeted
  scorer, rank proxy, diagnostics).

## Commands
- `bash scripts/download.sh` fetches ModelNet40. It is only needed to rebuild
  scenes (`scripts/build_scenes.sh`).
- `bash scripts/method.sh` runs the reference plus the post-hoc baselines on
  all scenes, at about 3–5 min per scene on one GPU.
- `bash scripts/baseline.sh` runs the above plus the visual hull.
- `bash scripts/evaluate_train.sh` writes `scoring/scores_train.json`.
  `bash scripts/evaluate_test.sh` (hidden) writes `scoring/scores_test.json`.
  `bash scripts/evaluate.sh` writes `scoring/scores.json` (train).
- `bash scripts/reproduce.sh` runs all of the above end to end.

## Results and hardening
See `scoring/reference.json` (anchors: three-seed means on test), `HARDENING.md`
(what changed in the final iteration, shortcut scores, variants, noise) and
`MILESTONES.md`.
