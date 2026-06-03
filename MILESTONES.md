# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 08:44] - method_runs
- Implemented a scaled MILo core pipeline with Gaussian pivots, Delaunay tetrahedra, learnable pivot SDF values, marching tetrahedra, and periodic re-triangulation.
- The method and method-independent evaluator ran end to end on the synthetic benchmark.

### [2026-06-03 09:05] - core_claim
- Candidate sweep selected a MILo core run that improves the post-hoc SDF baseline on the default scaled surface reconstruction setting.
- Reproduced metrics: baseline Chamfer 0.0698 and F-score 0.6849; MILo core Chamfer 0.0444 and F-score 0.6924, with mesh complexity tracked as constraints.

## Stop Justification
- Work is continuing toward `core_claim_plus` with a shifted synthetic setting.
