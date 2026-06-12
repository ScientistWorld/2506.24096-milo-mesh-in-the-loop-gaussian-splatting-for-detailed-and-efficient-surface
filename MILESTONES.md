# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-03 09:08] - none
- Reopened the prior scaled MILo scaffold because its previous scores used an oracle synthetic SDF inside `method/`.
- Moved synthetic surface generation into `data/` and revised the method to optimize trainable per-pivot SDF values, Gaussian centers, Delaunay tetrahedra, marching tetrahedra, and mesh-to-Gaussian depth consistency without an oracle SDF loss.
- Prepared a CPU test job to run the revised scaled benchmark and regenerate scores.

### [2026-06-03 09:11] - core_claim
- Continuation audit starts from the required `core_claim` reset.
- Audited the scaled MILo implementation: the method code contains the paper-identifiable mesh-in-the-loop computation rather than a surrogate model, and `eval/` reads saved artifacts without importing from `method/`.
- Found a packaging issue: `scoring/scores.json` is absent in the live workspace even though a prior job log showed a successful evaluation. Submitting a fresh current-code CPU job to regenerate scores and verify whether `core_claim_plus` can be restored.

### [2026-06-03 09:13] - core_claim
- CPU verification job `41472cfc-022` failed before running the method because Python could not resolve the tracked `data/` package from the script path.
- Fixed all reusable shell entry points to export `/home/user` on `PYTHONPATH`, preserving the separation between method, data, and evaluation code.
- Resubmitting the same current-code CPU verification sweep.

### [2026-06-03 09:27] - core_claim_plus
- CPU verification job `a03d8217-d5f` completed successfully.
- Regenerated `scoring/scores.json` for the default and shifted scaled surface-reconstruction experiments.
- MILo core improved Chamfer and F-score over the posthoc SDF baseline in both settings while keeping `gaussian_count` fixed, and `python validate.py --compare` passed all scoring and separation checks.

### [2026-06-04 00:00] - none
- Integrity audit found the scaled synthetic scaffold is MILo-inspired but does not implement the paper's full image-based 3DGS training and mesh-in-the-loop regularization pipeline.
- Downgraded the claimed milestone because `core_claim` cannot rest on the synthetic scaffold.
- Cloned the official MILo implementation and prepared a GPU smoke job that builds/runs the upstream Gaussian-pivot, Delaunay, and differentiable marching-tetrahedra path before any higher milestone is claimed.

### [2026-06-04 20:35] - none
- Final verification kept the downgrade: the scored synthetic benchmark validates, but it is not the paper's actual full algorithm and cannot justify `core_claim_plus`.
- Repaired the public scoring artifact so `scoring/scores.json` contains all metrics declared in `scoring/reference.json` and passes `python validate.py --compare`.
- Cleaned method-agnostic briefing and scoring guidance, removed generated cache artifacts, and left the official MILo GPU smoke test queued as the next required step.

### [2026-06-04 21:05] - none
- The first official smoke submission failed during environment setup before the job could run.
- Identified that `setup.sh` was installing unused renderer CUDA extensions for the smoke test; trimmed setup to the required Tetra-NeRF triangulation extension and added import-time stubs for unused renderer modules in the smoke script.
- Resubmitting the official MILo smoke test with the milestone still at `none`.

### [2026-06-04 21:18] - none
- The second setup attempt failed before job submission because workspace-local extension paths are unavailable inside `setup.sh`.
- Removed all local extension installs from setup and added a SciPy-backed shim for the Tetra-NeRF C++ triangulation import in the smoke script.
- Resubmitting a setup-safe smoke test; milestone remains `none` because this shimmed path is not enough to claim `method_runs`.

### [2026-06-04 21:35] - none
- GPU job `8c39274d-92e` reached the compute node but failed during import because `scene.__init__` pulled in the optional `simple_knn` training extension.
- Updated the smoke script to bypass heavy official package initializers with namespace stubs and to stub optional training/rendering extensions that this narrow path does not execute.
- Resubmitting the smoke test; milestone remains `none`.

### [2026-06-04 21:50] - none
- GPU job `6693d833-c41` completed successfully and wrote `outputs/official_milo_smoke/summary.json`.
- The smoke verified official Gaussian pivot extraction and official differentiable marching tetrahedra with nonzero gradients, but it used the SciPy Delaunay fallback, so this is still below `method_runs`.
- Updated the container definition to copy the Tetra-NeRF source into `/opt` and setup to install from that container-local path, then prepared another smoke run to try the real triangulation extension.

### [2026-06-04 21:55] - none
- The next container build failed before setup because Apptainer evaluated `%files` from the host build directory and could not resolve a relative `method/official_milo/...` source path.
- Changed the `%files` source to the host-visible workspace path reported in the build log while keeping runtime code paths under `/home/user`.
- Resubmitting the same official smoke retry; milestone remains `none`.

### [2026-06-04 22:05] - none
- Setup reached the Tetra-NeRF CMake build, but `nvcc` failed because its temporary output path pointed at a host scratch directory that is not valid inside the container.
- Updated `environment/setup.sh` to force compiler temporary files under `/tmp` before installing Python packages or CUDA extensions.
- Resubmitting the official smoke retry; milestone remains `none`.

### [2026-06-12 17:53] - none
- The next setup retry reached Tetra-NeRF CMake configuration but failed because PyTorch could not infer CUDA architectures without a visible GPU during setup.
- Added an explicit `TORCH_CUDA_ARCH_LIST` in `environment/setup.sh` for CUDA extension builds.
- Resubmitting the official MILo smoke retry; milestone remains `none` until the real triangulation extension runs successfully.

### [2026-06-12 18:00] - none
- Added a scaled image-supervised MILo run that optimizes Gaussian primitives from synthetic orthographic depth/opacity observations before running the nine-pivot Delaunay, trainable-SDF, marching-tetrahedra mesh loop.
- The method loss no longer uses target point distances; target points remain only in the saved artifact for the reusable evaluator.
- Submitting a CPU test job to run the default and shifted settings and regenerate `scoring/scores.json`; milestone remains `none` until those results finish and support the paper's central claim.
