# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-12 18:03] - none
- A method-fidelity audit found that the scaled scaffold is still MILo-inspired rather than a faithful enough implementation for `method_runs`.
- Prepared a compute-node job that runs the upstream MILo functional mesh smoke test before regenerating scaffold scores.
- No higher milestone is claimed until an official or faithful image-trained MILo path executes end-to-end.

### [2026-06-12 18:11] - none
- Added `method/milo_core/faithful_milo.py`, a scaled MILo path with RGB/depth/normal image training, importance-selected rotation-aware pivots, trainable per-pivot SDF values, marching tetrahedra, and mesh/Gaussian consistency losses.
- Updated `scripts/method.sh` and `scripts/run.sh` so the next job runs the faithful path on default and shifted settings after the official MILo smoke test.
- Syntax checks pass; runtime verification is deferred to the container job because login-node Python lacks the container-installed NumPy dependency.

### [2026-06-12 18:24] - none
- Job `33d30f11-ec6` ran end-to-end, including official MILo mesh smoke and both faithful scaled settings.
- The faithful scaled method was worse than the posthoc baseline on the primary geometry metrics, so `core_claim` is not claimed.
- Updated the faithful path to use conservative Gaussian-geometry learning rates, a stronger SDF learning rate, and best-internal-mesh artifact selection before resubmitting.

### [2026-06-12 18:32] - none
- Job `62ccbb30-2cf` improved default-setting F-scores over the posthoc baseline but still missed the primary Chamfer metric and failed on the shifted setting.
- Added Gaussian-render face consistency filtering, requiring two supported views per kept face, to reduce unsupported geometry without using evaluation targets.
- Resubmitting before raising any milestone.

## Stop Justification
- Not stopped; next action is a submitted verification job.
