# Experiments

## scene_reconstruction

Establishes how accurately and completely a method recovers the surface of a
real object, thin parts included, from calibrated multi-view photographs, under
a fixed budget on the size of the output mesh.

Each of the 10 held-out test scenes (4 visible training scenes for
development) is a warped ModelNet40 object on a textured platform seen by 40
calibrated 128 x 128 cameras. A submission is one triangle mesh per scene. The
evaluator renders the submitted mesh from a fixed rig of evaluation cameras,
takes the surface a viewer sees inside a crop box around the object, and
compares it with dense samples of the visible ground-truth object surface:

- `f_score_tau_0_01` (primary) and `f_score_tau_0_02`: surface precision and
  recall combined, at sub-pixel and about one-pixel tolerance;
- `chamfer_distance`: mean two-way surface distance (clipped);
- `thin_recall_tau_0_01`: how much of the thin structures (parts thinner than
  3 cm, or sheets seen from both sides) is recovered at the tight tolerance;
- `vertex_count`: mesh size inside the crop box. It is a constraint, not a
  goal: meshes above 30,000 vertices in the crop box fail the scene. It is
  reported but carries no ranking weight, because generic mesh simplification
  changes it without changing what was reconstructed.

Any invalid scene (missing, unreadable, degenerate, a triangle or patch soup,
over budget) counts with the worst value of every metric.

Comparisons shipped with the gym: the reference method, two post-hoc surface
extractions computed from the same kind of volumetric scene representation
(one on the same adaptive point set as the reference, one on a regular grid),
and a silhouette-only visual hull.
