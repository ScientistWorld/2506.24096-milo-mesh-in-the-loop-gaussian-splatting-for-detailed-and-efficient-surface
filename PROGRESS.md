# Progress

## What Works

- Paper analysis completed for the MILo core method.
- Added `method/milo_core/synthetic_milo.py`, a scaled implementation of the paper's core mesh-in-the-loop computation: Gaussian pivots, Delaunay tetrahedra, learnable SDF offsets, differentiable marching tetrahedra, periodic re-triangulation, and anti-erosion regularization.
- Added method-independent evaluation in `eval/evaluate_synthetic.py`.

## Results

- No reproduced runtime scores yet. A CPU smoke job is being submitted to run the benchmark and write `scoring/scores.json`.

## Remaining

- Run the submitted smoke job and inspect `scoring/scores.json`.
- If the MILo core result improves over the post-hoc baseline on geometry while preserving mesh compactness, update milestone to `core_claim`; otherwise tune the scaled benchmark and rerun.
- A full paper-scale T&T/DTU reproduction remains out of scope for the first job because the official stack requires several CUDA/CGAL extensions and large COLMAP datasets.

## Issues

- The official GitHub clone uses SSH submodule URLs. They were fetched via HTTPS for inspection, but the nested repository was removed because local validation flagged gitignored imports that would break a fresh clone.
- Local Python lacks `torch`; runtime validation is deferred to the container setup/job path where `environment/setup.sh` installs dependencies.

## Deviations from Paper

- Paper: multi-view image reconstruction on T&T, DTU, Mip-NeRF 360, and DeepBlending with full Gaussian splatting renderers. This workspace currently uses a deterministic synthetic surface benchmark to keep the first run tractable.
- Paper: CUDA/CGAL Delaunay and nvdiffrast mesh rendering inside full 3DGS training. This workspace uses SciPy Delaunay and a PyTorch marching-tetrahedra loop on CPU for the scaled benchmark. The algorithmic steps are preserved, but the rendering/data scale is reduced.
