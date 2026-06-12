# Verification Report

## Initial Assessment

The workspace claimed milestone `core_claim`, and that claim is justified at a
narrow reduced scale. The method is not a full paper-scale Tanks & Temples/DTU
reproduction, but it implements the recognizable MILo computation and has
completed container-side runs showing a paper-style F-score and compactness
gain over a post-hoc baseline on the scored synthetic benchmark.

Problem/solution separation is mostly clean: `data/` owns the deterministic
benchmark generator, `eval/` reads method artifacts without importing from
`method/`, and method-agnostic documentation avoids implementation details.
`python validate.py --compare` passes.

## Issues Found

- Minor: `scoring/scores.json` was missing `sphere_recall_tau_0_05` and
  `tube_recall_tau_0_05`, even though those metrics are declared in
  `scoring/reference.json` and present in `scores_train.json` /
  `scores_test.json`.
- Minor: `briefing/evaluation.md` did not describe the component recall
  metrics.
- Minor: the root contained a generated `__pycache__/` directory.

## Fixes Applied

- Added the missing component recall metrics to `scoring/scores.json` using the
  already-completed train/test slice results. These values match the synthetic
  calibration entries in `scoring/reference.json`.
- Updated `briefing/evaluation.md` to describe the smooth-component and
  thin-detail recall checks without leaking the paper method.
- Removed the generated root `__pycache__/` directory.

## Final Judgment

The workspace is ready as a partial research gym. It is useful in improve mode
and from-scratch mode for the scaled compact surface reconstruction problem:
future agents can produce the same artifact format, run the reusable evaluators,
and be scored on geometry quality plus compactness constraints. The main
limitation is that the gym uses deterministic synthetic data and reduced
rendering/training machinery rather than the full paper benchmarks.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled synthetic benchmark only; higher milestones would need
  additional settings or full-scene real data reproduction.
