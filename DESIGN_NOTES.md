# Design Notes

## What I Checked

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Checked that `evaluate_train.sh` points to `eval/train/` and `scoring/scores_train.json`, while `evaluate_test.sh` points to `eval/test/` and `scoring/scores_test.json`.
- Grepped for train/test cross-imports, hardcoded `METHOD_NAME=` defaults, paper-agreement metric names, and early `scoring/scores_train.json` / `scoring/scores_test.json` stubs.
- Confirmed the split evaluators read method artifacts and do not import from `method/`.
- Ran `bash -n` on both split wrapper scripts.

## What I Changed

- Added region-specific target recall metrics to both train and test evaluators:
  - `sphere_recall_tau_0_05`
  - `tube_recall_tau_0_05`
- These metrics use the neutral synthetic target generator labels, then apply the existing train/test point split. They make the split harder to game with a mesh that does well on the global majority surface while missing the thin tubular detail that the paper-style benchmark is meant to preserve.
- Updated `scoring/reference.json` with the new metrics and calibration placeholders so every active metric emitted by the split evaluators has a schema entry.
- Fixed scoring coefficients for lower-is-better active metrics: `chamfer_distance` and `hausdorff_p95` now use negative coefficients.
- Removed the paper-table context experiment from active split ranking by setting its metric coefficients to `0.0`. `tanks_temples_paper_mean` keeps an epsilon weight because `validate.py` requires every experiment weight to be strictly positive, but with zero coefficients it contributes no metric signal. The split evaluators do not compute that experiment, so it must remain static context rather than a scored future-method target.

## Runtime Concerns For The Runner Iteration

- The new `sphere_recall_tau_0_05` and `tube_recall_tau_0_05` values should be calibrated on real train/test outputs. If `tube_recall_tau_0_05` saturates near zero for all valid methods, loosen the threshold or reduce its coefficient rather than dropping the region-specific check.
- The split still uses two halves of one deterministic synthetic target. That is acceptable for lightweight artifact re-scoring, but a future stronger design could add a second artifact-backed scene if method runs become cheap enough.
- `evaluate_test.py` mirrors the artifact and method set from `scoring/scores_train.json` when present. This is intentional for zero-effort final testing, but the runner should confirm custom artifacts always include all train-scored method mesh pairs.
