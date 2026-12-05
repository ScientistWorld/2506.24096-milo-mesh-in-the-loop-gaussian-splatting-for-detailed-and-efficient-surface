# Targets

## scene_reconstruction (weight 1.0)

- **Primary benefit:** raise `f_score_tau_0_01` (mean over the test scenes).
- **Secondary benefits:** raise `f_score_tau_0_02` and `thin_recall_tau_0_01`
  (thin structures are where surface extraction usually fails), lower
  `chamfer_distance`.
- **Constraint (hard):** at most 30,000 mesh vertices (90,000 faces) inside the
  object crop box per scene, a real surface mesh (boundary-edge fraction at most
  0.1, no triangle/patch soups), valid finite geometry. A scene that breaks the
  constraint scores the worst value on every metric, so a method cannot buy
  accuracy with mesh density.
- `vertex_count` is reported (lower is better) with a zero ranking
  coefficient; compactness is enforced by the budget.

Reference anchors (`scoring/reference.json`) are the mean of three seeds of
the reference method on the test scenes; the seed standard deviation is
recorded next to them. Paper-reported numbers (Tanks and Temples, DTU) are kept
under `_paper_reported` for context only; they are not on this benchmark's
scale.
