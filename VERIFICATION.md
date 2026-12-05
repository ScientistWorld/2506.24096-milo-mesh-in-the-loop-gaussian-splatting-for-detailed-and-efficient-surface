# Verification (final)

- `python validate.py` passes (warnings only: a heuristic flags
  `np.random.default_rng` in the evaluators, which is used for fixed-seed
  subsampling of mesh samples, not to regenerate results).
- The hidden test was run as the gym runs it (`bash scripts/evaluate_test.sh`,
  no arguments) in the gym container in job F. It wrote
  `scoring/scores_test.json` with `milo`, `posthoc_delaunay`, `posthoc_tsdf`
  and `visual_hull`.
- Variants, seeds and shortcuts were scored by the same evaluator code on
  their own output directories. The results are in `notes/hardening/results/`,
  summarised in `notes/hardening/summary.md` and `HARDENING.md`.
