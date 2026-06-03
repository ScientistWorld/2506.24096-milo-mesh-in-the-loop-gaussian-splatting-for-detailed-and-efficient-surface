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
- Continuation audit found that the live workspace is missing
  `scoring/scores.json`, even though a prior job log showed the revised sweep
  completed with plausible MILo improvements over the posthoc baseline on two
  scaled settings.
- CPU verification job `41472cfc-022` failed before running the benchmark:
  `python method/milo_core/synthetic_milo.py` could not import the tracked
  `data/` package from the script directory.
- The reusable shell entry points now export `/home/user` on `PYTHONPATH`. A
  fresh CPU test job is being submitted with the current `scripts/run.sh` to
  regenerate `scoring/scores.json`, include all current metrics, and validate
  comparison output.

## Remaining

- Confirm the current-code run persists `scoring/scores.json` in the workspace.
- Inspect the new scores and restore `core_claim_plus` only if both scaled
  settings show MILo improving the primary surface metric over the baseline
  while preserving the compactness constraints tracked by the evaluator.
- A full paper-scale T&T/DTU reproduction remains out of scope for this first
  packaged benchmark because it requires large datasets and CUDA/CGAL/nvdiffrast
  integrations, but the official code is public at `https://github.com/Anttwo/MILo`.

## Issues

- Local Python on the login node lacks NumPy/Torch, so runtime checks must run
  through the container job. The existing setup log shows the container
  successfully installs NumPy, SciPy, Torch, and Trimesh.
- The first continuation job exposed an import packaging issue. This is fixed
  in `scripts/*.sh` by exporting the workspace root before invoking Python.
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
