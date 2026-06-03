# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

`scripts/evaluate.sh` evaluates a method artifact without importing from
`method/`. The artifact is an `.npz` file containing:

- `method_vertices`, `method_faces`: proposed mesh.
- `baseline_vertices`, `baseline_faces`: optional baseline mesh.
- `target_points`: target surface samples used only by evaluation.

Metrics:

- `chamfer_distance`: symmetric nearest-neighbor distance between sampled mesh
  surface points and target surface samples. Lower is better.
- `f_score_tau_0_05`: F-score using a 0.05 distance threshold. Higher is
  better.
- `vertex_count` and `face_count`: mesh complexity constraints. Lower is
  better when geometry quality is preserved.
- `gaussian_count`: compactness/resource constraint for the underlying
  Gaussian representation. Lower is better when geometry quality is preserved.

The evaluator writes `scoring/scores.json` with the same experiment and method
names as `scoring/reference.json`.
