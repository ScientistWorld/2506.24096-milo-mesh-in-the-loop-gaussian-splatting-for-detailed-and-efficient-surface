# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 18:55] - core_claim
- Job `0221478d-34d` completed successfully inside the packaged container.
- Verified official MILo smoke plus the faithful scaled image-supervised reproduction end to end.
- `milo_core` beat the posthoc SDF baseline on F@0.05/F@0.03 and mesh compactness with the same Gaussian count; `python validate.py --compare` passed.

### [2026-06-12 18:49] - core_claim
- Continued from a reset working milestone of `method_runs` and audited the existing implementation, evaluation, and deliverables.
- Fixed audit issues: sealed the default evaluator target, updated stale verification/method docs, corrected stale scoring constraints, and separated paper-reported T&T reference context from synthetic calibration targets.
- Restored `core_claim` narrowly: the scaled MILo path implements recognizable mesh-in-the-loop Gaussian pivot/SDF/marching-tetrahedra optimization and improves primary F-score plus compactness over the post-hoc baseline on the default synthetic benchmark.

### [2026-06-12 18:45] - core_claim
- Validated the official MILo mesh path smoke test: Gaussian pivots, Delaunay tetrahedra, differentiable marching tetrahedra, and nonzero gradients to Gaussian and SDF variables.
- Ran the faithful scaled image-supervised MILo benchmark on the synthetic thin-detail scene.
- Reproduced the central claim on the scored default setting: MILo improves the paper-style F@0.05 surface score over the posthoc SDF baseline while using the same 72 Gaussian budget and fewer mesh faces.
- `python validate.py --compare` passes with matching score/reference structure and clean eval/method separation.

## Stop Justification
- Stopping at `core_claim`: the packaged environment is runnable and validated, while higher milestones would require an additional successful setting beyond the remaining efficient scope.
