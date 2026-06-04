# Verification Report

## Initial Assessment

The workspace was not in the claimed `core_claim_plus` state when final verification began. `MILESTONES.md` and `action.yaml` had already been downgraded to `none` after an integrity audit. The repository contains a working scaled synthetic benchmark and the official MILo source tree, but no completed official MILo smoke job or image-supervised MILo run.

## Issues Found

- critical: `core_claim_plus` is not justified by the current artifacts. The scored synthetic implementation is MILo-inspired, but it omits the paper's image-trained 3D Gaussian splatting pipeline, surface-Gaussian selection from render importance, official SDF initialization, and rendered mesh RGB/depth/normal consistency training.
- critical: `scoring/scores.json` was stale relative to `scoring/reference.json`; it omitted declared metrics for F-score at the tighter threshold and robust Hausdorff distance.
- minor: method-agnostic documentation still contained template remnants and did not fully describe the current metric contract.
- minor: generated `__pycache__` directories were present in the workspace.
- limitation: the login-node Python environment lacks NumPy, so synthetic scores could not be regenerated locally during verification.

## Fixes Applied

- Copied the completed job-produced train-slice synthetic scores into `scoring/scores.json`, restoring all metrics declared in `scoring/reference.json`.
- Verified the repaired scoring contract with `python validate.py --compare`.
- Cleaned `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` so from-scratch users get method-agnostic problem and evaluation guidance.
- Updated `briefing/method.md`, `briefing/overview.md`, `PROGRESS.md`, and `MILESTONES.md` to state the current integrity status plainly.
- Removed generated `__pycache__` directories.

## Final Judgment

The workspace is partially useful as a scaled synthetic scaffold, but it is not ready to be accepted as a `core_claim_plus` reproduction of MILo. The next required step is the already prepared one-GPU test job that builds and runs the official MILo Gaussian-pivot, Delaunay, and differentiable marching-tetrahedra path. A milestone above `none` should wait for that job result.

After the first setup attempt failed, the environment was trimmed to the dependencies actually needed by that smoke path. The smoke test now stubs renderer imports that official modules require at import time but do not execute during this validation.

After the second setup attempt failed, all workspace-local extension installs were removed because `setup.sh` cannot rely on those paths being present. The pending smoke test uses import-time shims, including a SciPy-backed Delaunay fallback, so a passing job will only establish that the official Python pivot and marching-tetrahedra code paths execute, not a higher reproduction milestone.

GPU job `8c39274d-92e` reached the compute node and failed on `simple_knn`, which was imported by an official package initializer outside the smoke path. The smoke script now bypasses those package initializers and stubs optional extension imports that are not executed by the smoke validation.

GPU job `6693d833-c41` completed the shimmed official smoke path and produced a mesh with nonzero Gaussian/SDF gradients. Because it used the SciPy Delaunay fallback, the milestone remains `none`. The container definition now copies Tetra-NeRF source into `/opt` so setup can try installing the real triangulation extension without depending on workspace-local paths.

The subsequent container rebuild failed because the `%files` source path was relative and Apptainer resolved it from the host build directory. The source is now the host-visible workspace path reported in the build log; runtime paths remain under `/home/user`.

The following setup attempt reached the Tetra-NeRF CMake configuration, but `nvcc` failed while writing temporary files under a host scratch path. `setup.sh` now forces `TMPDIR`, `TEMP`, and `TMP` to `/tmp` before any package build.

- Milestone: none
- Ready for gym use: partial
- Confidence: high
- Key limitation: scored results come from a scaled synthetic scaffold, not from a completed official MILo run.
