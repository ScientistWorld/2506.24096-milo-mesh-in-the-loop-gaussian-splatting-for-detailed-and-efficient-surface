# Verification Report

## Current Assessment

The workspace contains a runnable scaled MILo reproduction and the official
MILo source tree. The active method path is
`method/milo_core/faithful_milo.py`, called by `scripts/method.sh`.

The implementation is not a full paper-scale reproduction. It replaces real
COLMAP scenes and CUDA/nvdiffrast rendering with deterministic synthetic
orthographic RGB/depth/normal observations and lightweight differentiable
renderers. However, the core MILo computation is recognizable: Gaussian
importance selection, rotated Gaussian pivots, Delaunay tetrahedra, trainable
per-pivot SDF values, differentiable marching tetrahedra, and mesh/Gaussian
consistency losses.

## Audit Fixes Applied

- Updated stale method documentation to point at `faithful_milo.py`.
- Changed the default evaluator to regenerate the fixed synthetic target from
  `data/` instead of trusting method-authored `target_points` in the artifact.
- Added a paper-reported Tanks & Temples mean reference experiment from Tables
  1 and 2, while keeping the runnable synthetic benchmark marked as a scaled
  replacement.
- Narrowed the claim language: the current evidence supports primary
  F-score/compactness improvement, not a broad improvement across every
  geometry metric.

## Final Judgment

Milestone: `core_claim`, narrowly scoped.

Final container job `0221478d-34d` verified this state end to end: official
MILo smoke, `scripts/method.sh`, default/train/test evaluation, and
`python validate.py --compare` all completed with exit code 0.

The default scored experiment supports the central MILo idea at reduced scale:
the mesh-in-the-loop method improves F@0.05 and F@0.03 over a post-hoc SDF
baseline while holding `gaussian_count` fixed and reducing mesh faces. Chamfer
and Hausdorff are worse, so higher milestones require additional settings or
stronger secondary-metric results.
