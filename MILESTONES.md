# Reproduction Milestones

**Current: none**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-03 07:55] - none
- Read the MILo paper and identified the core algorithmic pieces: Gaussian pivots, Delaunay tetrahedralization, learnable SDF values, differentiable marching tetrahedra, and mesh-volume/regularization losses.
- Added a scaled synthetic benchmark that preserves those core computational steps and is ready for a CPU smoke job.

## Stop Justification
- Not stopped. A compute job is being submitted to validate `method_runs`.
