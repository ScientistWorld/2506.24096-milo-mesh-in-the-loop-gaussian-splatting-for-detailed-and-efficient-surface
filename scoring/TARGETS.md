# Targets

## synthetic_surface_reconstruction

Optimize geometric reconstruction of the scaled thin-detail surface.

- Primary benefit: increase `f_score_tau_0_05`, matching the paper's main
  Tanks & Temples full-scene reconstruction metric.
- Secondary benefits: reduce `chamfer_distance`, increase
  `f_score_tau_0_03`, and reduce `hausdorff_p95`.
- Constraints: keep `vertex_count`, `face_count`, and `gaussian_count` low
  while improving geometry. A method that only improves accuracy by emitting a
  much denser mesh or larger Gaussian set is not satisfying the compactness
  requirement.
