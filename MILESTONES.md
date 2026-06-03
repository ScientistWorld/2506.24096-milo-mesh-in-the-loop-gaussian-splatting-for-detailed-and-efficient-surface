# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 09:08] - none
- Reopened the prior scaled MILo scaffold because its previous scores used an oracle synthetic SDF inside `method/`.
- Moved synthetic surface generation into `data/` and revised the method to optimize trainable per-pivot SDF values, Gaussian centers, Delaunay tetrahedra, marching tetrahedra, and mesh-to-Gaussian depth consistency without an oracle SDF loss.
- Prepared a CPU test job to run the revised scaled benchmark and regenerate scores.

### [2026-06-03 09:11] - core_claim
- Continuation audit starts from the required `core_claim` reset.
- Audited the scaled MILo implementation: the method code contains the paper-identifiable mesh-in-the-loop computation rather than a surrogate model, and `eval/` reads saved artifacts without importing from `method/`.
- Found a packaging issue: `scoring/scores.json` is absent in the live workspace even though a prior job log showed a successful evaluation. Submitting a fresh current-code CPU job to regenerate scores and verify whether `core_claim_plus` can be restored.

### [2026-06-03 09:13] - core_claim
- CPU verification job `41472cfc-022` failed before running the method because Python could not resolve the tracked `data/` package from the script path.
- Fixed all reusable shell entry points to export `/home/user` on `PYTHONPATH`, preserving the separation between method, data, and evaluation code.
- Resubmitting the same current-code CPU verification sweep.
