# Verification Report

## Initial Assessment

The workspace did not substantiate the claimed `core_claim_plus` state at
verification time. `MILESTONES.md`, `action.yaml`, and the existing progress
notes had already downgraded the reproduction to `none` after an integrity
audit. The repository contains a structurally valid scaled synthetic benchmark
and the official MILo source tree, but the scored results are not from a
completed image-supervised MILo run.

## Issues Found

- critical: `core_claim_plus` is not justified by the current artifacts. The
  scored synthetic implementation is a useful benchmark scaffold, but it omits
  the paper's full image-trained Gaussian-splat pipeline and rendered
  mesh-consistency optimization.
- critical: the container definition contained a scheduler-host-specific
  `%files` source path. That would break a fresh container build outside this
  exact workspace location.
- minor: generated Python `__pycache__` files were present under `method/`.
- minor: `reference.json` used synthetic calibration targets without explicitly
  stating that those values are not paper-reported table values.

## Fixes Applied

- Kept the milestone at `none` rather than restoring the unsupported
  `core_claim_plus` claim.
- Removed the host-specific `%files` entry from `environment/container.def` and
  clarified that the optional Tetra-NeRF extension install is skipped unless a
  future portable build provides that source under `/opt`.
- Removed generated Python cache directories under `method/`.
- Added notes to `scoring/reference.json` explaining that the runnable
  reference values are scaled synthetic calibration targets, with published
  paper numbers preserved only as context.
- Made `reference.json` experiment descriptions task-focused rather than
  method-specific.
- Re-ran `python validate.py --compare`; scoring and separation checks pass.

## Final Judgment

This workspace is partially usable as a scaled synthetic surface-reconstruction
gym, including reusable evaluation code, train/test score slices, compactness
constraints, and method-agnostic experiment documentation. It is not ready to
be accepted as a reproduction of MILo's paper-level core claim. A future
iteration would need to run the actual official image-supervised MILo pipeline,
or at minimum a faithful scaled version of that full training procedure, before
claiming `method_runs` or higher.

- Milestone: none
- Ready for gym use: partial
- Confidence: high
- Key limitation: scored results come from a scaled synthetic scaffold, not a
  completed official MILo reproduction.
