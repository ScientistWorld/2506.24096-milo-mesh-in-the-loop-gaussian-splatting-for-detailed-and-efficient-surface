# Constraints

Future methods must use the same synthetic target generation, target sample
counts, fixed seeds, and evaluation scripts when reporting the two scored
experiments. They may change the method implementation, but must write the same
artifact format consumed by `scripts/evaluate.sh`.

Resource scaling is constrained by the reported complexity metrics. Increasing
the Gaussian primitive count or producing a denser mesh is allowed only when the
resulting `gaussian_count`, `vertex_count`, and `face_count` remain visible to
the evaluator and are scored.

For the default experiment, the benchmark seed, target sample count, and
initial primitive budget configured by the reproduction scripts must remain
fixed unless the changed primitive budget is reported through `gaussian_count`.
For the shifted experiment, the shifted seed and sample count must remain fixed.

## Compliance Checklist

- [ ] The artifact is evaluated by `scripts/evaluate.sh` without modifying eval
  code.
- [ ] The target surface generator in `data/synthetic_milo/surface.py` is
  unchanged.
- [ ] Any change to primitive budget is visible in `gaussian_count`.
- [ ] Any denser mesh is visible in `vertex_count` and `face_count`.
