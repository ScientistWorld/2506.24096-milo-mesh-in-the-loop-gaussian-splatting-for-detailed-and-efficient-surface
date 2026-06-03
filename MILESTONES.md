# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-03 08:44] - method_runs
- Implemented a scaled MILo core pipeline with Gaussian pivots, Delaunay tetrahedra, learnable pivot SDF values, marching tetrahedra, and periodic re-triangulation.
- The method and method-independent evaluator ran end to end on the synthetic benchmark.

### [2026-06-03 09:05] - core_claim
- Candidate sweep selected a MILo core run that improves the post-hoc SDF baseline on the default scaled surface reconstruction setting.
- Reproduced metrics: baseline Chamfer 0.0698 and F-score 0.6849; MILo core Chamfer 0.0444 and F-score 0.6924, with mesh complexity tracked as constraints.

### [2026-06-03 09:41] - core_claim_plus
- Ran the same MILo core pipeline on a shifted seed and slightly larger synthetic target sample.
- Shifted setting results: baseline Chamfer 0.0691 and F-score 0.7230; MILo core Chamfer 0.0425 and F-score 0.7321, with vertex and face counts reported as compactness constraints.
- `python validate.py --compare` passes with both experiments in `scoring/scores.json`.

## Stop Justification
- Stopping at `core_claim_plus`: the scaled method reproduces the central MILo claim on two settings. Extending to paper-scale T&T/DTU would require the full CUDA/CGAL/nvdiffrast Gaussian-splatting stack and large COLMAP datasets, which is beyond the scoped CPU benchmark but documented as a deviation.
