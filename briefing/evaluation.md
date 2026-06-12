# Evaluation

`scripts/evaluate.sh` evaluates a method artifact without importing from
`method/`. The artifact is an `.npz` file containing:

- `method_vertices`, `method_faces`: proposed mesh.
- `baseline_vertices`, `baseline_faces`: optional baseline mesh.
- `target_points`: legacy traceability field. The default evaluator
  regenerates fixed benchmark targets from `data/` instead of trusting this
  method-authored array.
- `gaussian_centers`: Gaussian primitive centers used to report primitive
  budget.

Metrics:

- `f_score_tau_0_05`: F-score using a 0.05 distance threshold. Higher is
  better. This is the primary metric for the scaled full-scene benchmark,
  matching the paper's Tanks & Temples protocol.
- `chamfer_distance`: symmetric nearest-neighbor distance between sampled mesh
  surface points and target surface samples. Lower is better. It is retained as
  a secondary DTU-style geometry check.
- `f_score_tau_0_03`: F-score using a stricter 0.03 distance threshold. Higher
  is better.
- `hausdorff_p95`: robust worst-region nearest-neighbor distance, computed as
  the larger 95th percentile in the two Chamfer directions. Lower is better.
- `sphere_recall_tau_0_05` and `tube_recall_tau_0_05`: target-side recall on
  the smooth and thin-detail components at the 0.05 threshold. Higher is
  better. These component checks prevent methods from improving the global
  score by ignoring either the main surface or the thin structure.
- `vertex_count` and `face_count`: mesh complexity constraints. Lower is
  better when geometry quality is preserved.
- `gaussian_count`: primitive-budget constraint. Lower is better when geometry
  quality is preserved.

The evaluator writes `scoring/scores.json` with experiment and method names
matching `scoring/reference.json`.
