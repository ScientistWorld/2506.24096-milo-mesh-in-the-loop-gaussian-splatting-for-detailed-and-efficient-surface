# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 19:07] - core_claim
- Audited the continued workspace after milestone reset.
- Confirmed `eval/` remains independent from `method/`, existing scores pass
  `python validate.py --compare`, and the method code implements the
  recognizable MILo mesh-in-the-loop computation at reduced scale.
- Fixed the reusable reproduction path so `scripts/run.sh` again runs the
  official MILo smoke test, default scaled method, evaluation, train/test
  scoring, and validation instead of an exploratory shifted sweep.

### [2026-06-12 18:53] - core_claim
- Verified the official MILo functional smoke path in the compute container.
- Ran the scaled image-supervised MILo benchmark end to end.
- `milo_core` improved paper-style F-score over the post-hoc SDF baseline on
  the default synthetic full-scene setting while using the same Gaussian count
  and fewer mesh faces.

## Stop Justification
- Not stopped; current work is submitting the restored end-to-end reproduction
  path for container verification.
