# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 18:45] - core_claim
- Validated the official MILo mesh path smoke test: Gaussian pivots, Delaunay tetrahedra, differentiable marching tetrahedra, and nonzero gradients to Gaussian and SDF variables.
- Ran the faithful scaled image-supervised MILo benchmark on the synthetic thin-detail scene.
- Reproduced the central claim on the scored default setting: MILo improves the paper-style F@0.05 surface score over the posthoc SDF baseline while using the same 72 Gaussian budget and fewer mesh faces.
- `python validate.py --compare` passes with matching score/reference structure and clean eval/method separation.

## Stop Justification
- Not stopped; current runnable environment has reached `core_claim`. Higher milestones would require an additional successful setting.
