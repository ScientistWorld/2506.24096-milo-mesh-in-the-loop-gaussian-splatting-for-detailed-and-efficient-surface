# Targets

## synthetic_surface_reconstruction

Optimize geometric reconstruction of the scaled thin-detail surface.

- Primary benefit: reduce `chamfer_distance`.
- Secondary benefits: increase `f_score_tau_0_05` and `f_score_tau_0_03`;
  reduce `hausdorff_p95`.
- Constraints: keep `vertex_count`, `face_count`, and `gaussian_count` low
  while improving geometry. A method that only improves accuracy by emitting a
  much denser mesh or larger Gaussian set is not satisfying the compactness
  requirement.

## synthetic_surface_reconstruction_shifted

Optimize geometric reconstruction under a shifted random seed and slightly
larger target sample.

- Primary benefit: reduce `chamfer_distance`.
- Secondary benefits: increase `f_score_tau_0_05` and `f_score_tau_0_03`;
  reduce `hausdorff_p95`.
- Constraints: keep `vertex_count`, `face_count`, and `gaussian_count` low
  while improving geometry, so the result still reflects compact
  reconstruction.
