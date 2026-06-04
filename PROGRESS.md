# Progress

## What Works

- Paper analysis identified MILo's required computational steps: image-trained
  3D Gaussian splatting, surface-Gaussian selection, rotation-aware Gaussian
  pivots, Delaunay tetrahedralization, trainable per-pivot SDF values,
  differentiable marching tetrahedra, and mesh-in-the-loop RGB/depth/normal
  regularization.
- The previous `method/milo_core/synthetic_milo.py` scaffold runs a small
  synthetic mesh loop, but an integrity audit found it is not sufficient for
  `core_claim` because it omits the paper's image-based 3DGS training,
  importance-based surface Gaussian selection, official SDF initialization, and
  rendered mesh consistency losses.
- The official upstream MILo repository is now present under
  `method/official_milo/`, with submodules fetched over HTTPS.
- `method/official_milo_smoke.py` is prepared to verify the official functional
  mesh path on a GPU: Gaussian pivots, Tetra-NeRF Delaunay triangulation,
  MILo's differentiable marching tetrahedra extraction, and gradients back to
  Gaussian/SDF variables.

## Results

- No official MILo job has completed yet in the current integrity-corrected
  workspace, so the current milestone is `none`.
- Final verification repaired `scoring/scores.json` from the completed synthetic
  train-slice artifacts so it now contains every metric declared in
  `scoring/reference.json`; `python validate.py --compare` passes.
- Previous synthetic scaffold scores showed a mesh-loop improvement over a
  posthoc baseline, but those numbers are not being used to claim reproduction
  progress because the implementation was not the paper's actual algorithm.
- The next job will build the CUDA/CGAL Tetra-NeRF triangulation environment
  and run `method/official_milo_smoke.py`, producing
  `outputs/official_milo_smoke/summary.json` if the official functional path is
  executable.

## Remaining

- Run the official MILo smoke job to establish `method_runs`.
- After the official components build and execute, add a tiny COLMAP-style
  image dataset or a small public scene and run a scaled image-supervised MILo
  training/extraction experiment for `core_claim`.
- Rebuild `scoring/scores.json` only from artifacts produced by the official
  or faithful scaled implementation.

## Issues

- Local Python on the login node lacks the CUDA extension stack, so official
  runtime checks must run through the submitted container job.
- Local Python also lacks NumPy, so final verification did not regenerate
  synthetic scores on the login node; it reused the completed job artifacts and
  validated the scoring schema.
- The first official smoke submission failed during environment setup because
  setup tried to install unused renderer CUDA extensions and timed out after a
  missing editable-path error. The setup now installs only the Tetra-NeRF
  triangulation extension required by the smoke test, and the smoke script
  stubs renderer imports that are not executed by this path.
- The official Tetra-NeRF triangulation submodule assumed a manual CMake build;
  `setup.py` has been patched so `setup.sh` can build it through pip.
- Full paper-scale T&T/DTU reproduction likely exceeds the remaining 3 GPU-hour
  budget, so the next target is a faithful scaled image-supervised run rather
  than the full benchmark tables.

## Deviations from Paper

- Paper: full 3D Gaussian splatting training from images for 18k iterations on
  T&T, DTU, Mip-NeRF 360, and DeepBlending.
- Previous scaffold: a deterministic synthetic benchmark covering a simplified
  mesh phase after a compact Gaussian set has been initialized near the target
  surface. It is retained as exploratory code, not as a valid `core_claim`
  reproduction.
- Paper: CUDA/CGAL Delaunay, nvdiffrast rendering, RGB/depth/normal losses.
- Current official smoke path: upstream CUDA/CGAL Delaunay, official Gaussian
  pivot extraction, and official differentiable marching tetrahedra are being
  packaged first. Image-supervised training and renderer-based losses remain to
  be run after the smoke job succeeds.
