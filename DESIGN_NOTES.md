Train/test evaluation design pass, 2026-06-04.

Checked:
- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Confirmed the shell wrappers point at the correct split directories and score files, and `bash -n` passes for both wrappers.
- Grepped for train/test cross references, paper-agreement metric names, and early `scoring/scores_train.json` / `scoring/scores_test.json` stubs.
- Confirmed the split evaluators read method artifacts rather than importing `method/`.

Changed:
- Fixed a method-controlled ground-truth leak. The first pass read `target_points` from each method artifact, so a shortcut method could rewrite the target in its output and score well on both visible and held-out slices. Train and test now regenerate target samples from the neutral `data.synthetic_milo.surface` benchmark definition and only read meshes plus optional Gaussian centers from the artifact.
- Made the held-out test slice use independent target sample seeds from the visible train slice while keeping the same target distribution and comparable sample counts. This should expose methods that overfit visible target samples without penalizing methods that learn the underlying surface.
- Added `f_score_tau_0_03` and `hausdorff_p95` to both train and test evaluators. These triangulate the geometric quality objective beyond the headline Chamfer and 0.05 F-score, making coarse threshold tuning and localized holes easier to detect.
- Updated `scoring/reference.json` with the new metric entries and added required `higher_is_better`, `coefficient`, and `description` fields for all split-evaluation metrics.

Runtime concerns for the next iteration:
- The new target loading imports `data.synthetic_milo.surface`, which uses Torch. The existing environment already needs Torch for the method, but the runner should confirm split evaluation still works inside the final container.
- `hausdorff_p95` and the tighter 0.03 F-score may be harsher than the first-pass metrics on the current scaled reproduction. If either saturates near all-zero or all-perfect, adjust thresholds rather than dropping the triangulation idea.
- The split evaluators still report `gaussian_count` as zero when an artifact omits `gaussian_centers`. That is method-independent for non-Gaussian submissions, but a Gaussian method could under-report this auxiliary budget. The mesh compactness constraints (`vertex_count`, `face_count`) are the stronger resource checks.
- Top-level `scripts/evaluate.sh` and `eval/evaluate_synthetic.py` remain the original reproduction evaluator and were outside this iteration's edit scope. This pass only tightened `eval/train/`, `eval/test/`, their wrappers, and the split scoring schema.
