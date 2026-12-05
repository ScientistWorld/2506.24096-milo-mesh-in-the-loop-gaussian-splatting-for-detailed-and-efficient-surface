# Constraints

What a method may not change:

- The scenes: inputs are exactly `data/scenes/<split>/<id>/cameras.json` and
  `images/*.png`. Do not use ground truth, the hidden test configuration, or
  any external 3D model (in particular, do not retrieve or fit ModelNet40 CAD
  models; the scenes were built from it).
- The evaluators (`eval/train/`, `eval/test/`), their crop boxes, thresholds,
  evaluation camera rig, sample counts, budget and validity rules.
- The output contract: one PLY triangle mesh per scene at
  `outputs/meshes/<method_name>/<scene_id>.ply`, for every test scene. Missing
  scenes score the worst value.

What a method may change: everything inside the reconstruction, including the
scene representation, optimisation, schedule, number of primitives, surface
extraction and any post-processing of its own mesh, as long as each test mesh
respects the budget (at most 30,000 vertices / 90,000 faces in the crop box,
2,000,000 faces in the file) and is a real surface mesh.

Compliance checklist:

- [ ] Meshes are produced from the scene images and cameras only.
- [ ] `bash scripts/evaluate_train.sh` and the hidden `scripts/evaluate_test.sh`
      run unmodified.
- [ ] Every test scene has a mesh within the budget.
