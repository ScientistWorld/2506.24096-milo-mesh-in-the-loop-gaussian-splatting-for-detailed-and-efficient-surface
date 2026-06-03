# Progress

## What Works

- Paper analysis identified MILo's required computational steps: Gaussian
  pivots, Delaunay tetrahedralization, trainable per-pivot SDF values,
  differentiable marching tetrahedra, mesh-in-the-loop consistency losses, and
  compactness metrics.
- `data/synthetic_milo/surface.py` defines the deterministic scaled benchmark
  surface and initial compact Gaussian set.
- `method/milo_core/synthetic_milo.py` implements the scaled mesh-in-the-loop
  phase without an analytic target SDF loss: it optimizes Gaussian centers and
  trainable SDF values, rebuilds Delaunay connectivity periodically, extracts a
  mesh every step, and uses geometric plus mesh-to-Gaussian depth consistency
  losses.
- `eval/evaluate_synthetic.py` evaluates saved artifacts without importing
  from `method/`.

## Results

- Previous scaffold results are obsolete because the method has been revised to
  remove oracle SDF supervision.
- A new CPU test job is being submitted to run the revised candidate sweep and
  regenerate `scoring/scores.json`.

## Remaining

- Confirm the revised method executes inside the container.
- Inspect the new scores and only claim `method_runs` or `core_claim` if the
  job result supports it.
- A full paper-scale T&T/DTU reproduction remains out of scope for this first
  packaged benchmark because it requires large datasets and CUDA/CGAL/nvdiffrast
  integrations, but the official code is public at `https://github.com/Anttwo/MILo`.

## Issues

- Local Python on the login node lacks NumPy/Torch, so runtime checks must run
  through the container job. The existing setup log shows the container
  successfully installs NumPy, SciPy, Torch, and Trimesh.
- The scaled benchmark substitutes synthetic surface observations for the
  paper's full multi-view image datasets.

## Deviations from Paper

- Paper: full 3D Gaussian splatting training from images for 18k iterations on
  T&T, DTU, Mip-NeRF 360, and DeepBlending.
- This workspace: a deterministic synthetic benchmark covering the MILo mesh
  phase after a compact Gaussian set has been initialized near the target
  surface.
- Paper: CUDA/CGAL Delaunay, nvdiffrast rendering, RGB/depth/normal losses.
- This workspace: SciPy Delaunay, PyTorch marching tetrahedra, and lightweight
  orthographic mesh-to-Gaussian depth consistency to preserve the core
  mesh-in-the-loop computation at small scale.
