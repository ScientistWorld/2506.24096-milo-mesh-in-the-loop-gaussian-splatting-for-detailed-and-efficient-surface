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
- The reusable shell entry points now export `/home/user` on `PYTHONPATH`.
  Retry job `a03d8217-d5f` completed successfully, regenerated
  `scoring/scores.json`, and passed `python validate.py --compare`.

Reproduced scaled scores:

| Experiment | Method | Chamfer ↓ | F-score ↑ | Vertices ↓ | Faces ↓ | Gaussians ↓ |
|---|---|---:|---:|---:|---:|---:|
| `synthetic_surface_reconstruction` | `posthoc_sdf_baseline` | 0.0799 | 0.3161 | 778 | 1252 | 72 |
| `synthetic_surface_reconstruction` | `milo_core` | 0.0424 | 0.7054 | 1667 | 2679 | 72 |
| `synthetic_surface_reconstruction_shifted` | `posthoc_sdf_baseline` | 0.0698 | 0.3502 | 927 | 1526 | 84 |
| `synthetic_surface_reconstruction_shifted` | `milo_core` | 0.0418 | 0.7109 | 1976 | 3047 | 84 |

## Remaining

- The current packaged environment reaches `core_claim_plus`: the core claim is
  reproduced on two scaled settings with the evaluator reading saved method
  artifacts.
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
