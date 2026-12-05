# Hardening report (final iteration)

## Summary

The red-team audit (`REDTEAM.md`) found that the previous gym did not reward
better research. It was a synthetic sphere-plus-tube scene with 72 Gaussians
and a renderer without occlusion:
- **The test target leaked.** The task input was the ground-truth generator,
  and the hidden test imported it from the agent-writable `data/`.
- **Shortcuts beat the reference.** A point cloud of the regenerated test
  samples scored F = 1.0, a hand-written analytic mesh 0.69, and a convex hull
  of the provided primitives also beat the reference.
- **The score ignored quality.** Better-fitting variants and the
  key-idea-removed ablation landed inside seed noise.
- **The anchor was the luckiest seed.**

Patching that design could not fix it, so the gym was rebuilt. The previous
session started the rebuild; this one finished it:

| | before (synthetic gym) | after (this gym) |
|---|---|---|
| data | one analytic sphere + tube, 4 orthographic 32 px views rendered by the method itself from the generator | 14 scenes of real ModelNet40 CAD objects, each bent by a private smooth warp, on a textured platform, 40 calibrated perspective 128 px views (rendered once, committed) |
| test target | regenerable from `data/` | 10 held-out scenes whose recipe (object, yaw, scale, warp seed) and dense ground truth (150k visible-surface samples) exist only in `eval/test/` |
| method | 72 Gaussians, centre splatting without occlusion, image-loss mesh pick | pure-PyTorch MILo: occlusion-aware Gaussian renderer, densification, importance sampling, 9 pivots per Gaussian, Delaunay + differentiable marching tetrahedra in the loop, L_vol + L_MD + L_MN + L_erosion + L_interior, final mesh from the final state (`briefing/method.md`) |
| evaluation | area samples vs 800 sparse targets; agent-written method list | z-buffer **visible surface** of every mesh under `outputs/meshes/`, from a fixed 64-view rig, vs dense ground truth; F@1 cm (primary), F@2 cm, Chamfer, thin-part recall; hard 30k-vertex budget; worst values for any invalid scene |
| anchor | best of 3 seeds | mean of 3 seeds (std stored in `reference.json`) |

## Do better results score higher? Yes, now

All numbers below are hidden-test means over the 10 test scenes, scored by
`eval/test/evaluate.py` exactly as `scripts/evaluate_test.sh` runs it.
Coefficients are F@1cm 1.0, thin recall 0.5, F@2cm 0.25, Chamfer 0.1, vertex
count 0. The proxy rank divides each improvement by the metric's std over the
honest runs (reference seeds, variants and baselines, as in REDTEAM.md); the
real normaliser is the spread over future attempts. The script is
`notes/hardening/rank_proxy.py`, and the full table is in
`notes/hardening/summary.md`.

| run | F@1cm | F@2cm | Chamfer | thin R@1cm | vertices | proxy rank |
|---|---|---|---|---|---|---|
| reference seed 0 (shipped run) | 0.549 | 0.833 | 0.0153 | 0.567 | 13.5k | +0.19 |
| reference seed 1 | 0.525 | 0.819 | 0.0167 | 0.562 | 13.2k | −0.21 |
| reference seed 2 | 0.542 | 0.829 | 0.0158 | 0.554 | 13.3k | +0.02 |
| **better:** 2x longer schedule (half the paper's 18k iterations instead of a quarter) | **0.614** | 0.831 | 0.0157 | **0.640** | 13.3k | **+1.38** |
| **weaker:** official SDF-reset stop (13k/18k) | 0.474 | 0.634 | 0.0275 | 0.648 | 16.0k | −1.21 |
| **weaker:** 1/8 schedule | 0.262 | 0.644 | 0.0204 | 0.227 | 6.2k | −5.90 |
| paper's dense model (all Gaussians kept, same 3,000 pivot Gaussians) | 0.536 | 0.799 | 0.0176 | 0.580 | 12.4k | −0.06 |
| baseline: post-hoc Delaunay (same pivots, no mesh in the loop), 3 seeds | 0.459 ± 0.003 | 0.846 | 0.0135 | 0.444 | 11.8k | −1.41 … −1.63 |
| baseline: post-hoc TSDF (2.5 cm grid), 3 seeds | 0.475 ± 0.004 | 0.697 | 0.0300 | 0.465 | 19.0k | −1.83 … −1.98 |
| baseline: visual hull (silhouettes only) | 0.232 | 0.341 | 0.0505 | 0.337 | 19.1k | −7.15 |
| MILo's final Gaussians meshed post hoc (fused SDF) | 0.463 | 0.860 | 0.0128 | 0.447 | 12.7k | −1.39 |

Before (REDTEAM.md, old gym), the better variants scored proxy rel −0.25 to
−0.68. The key-idea-removed ablation scored −0.24, and seed noise was ±0.20.
Now:
- **Noise:** the three reference seeds span −0.21 … +0.19 (F@1cm std 0.010).
- **Better variant:** the longer schedule scores +1.38. That is +0.077 F@1cm
  and +0.075 thin recall, about 7 seed stds.
- **Weaker variants:** the official reset schedule scores −1.21 and the 1/8
  schedule −5.90.
- **Dense model:** it does not help at this scale (−0.06, inside the noise).
  It gains thin recall but loses F@2cm.
- **Paper's claim (mesh in the loop beats post-hoc extraction from the same
  Gaussians and pivots):** the paired per-seed F@1cm gain over post-hoc
  Delaunay is +0.086 / +0.067 / +0.087, and the thin-recall gain is +0.12. It
  holds on every seed. The two post-hoc baselines sit 1.4–2.0 proxy units
  below the reference.

**Train vs test.** The same ordering holds on the 4 training scenes, but the
training scenes are easier:

| train | F@1cm | F@2cm | Chamfer | thin R@1cm |
|---|---|---|---|---|
| MILo | 0.707 | 0.859 | 0.0150 | 0.652 |
| post-hoc TSDF | 0.663 | 0.861 | 0.0137 | 0.532 |
| post-hoc Delaunay | 0.616 | 0.878 | 0.0136 | 0.504 |
| visual hull | 0.330 | 0.459 | — | — |

The test objects (airplane, desk, table, bench, upholstered chairs) are more
complex than the training ones (chair, lamp, plant, stool), so absolute values
are about 0.17 F@1cm lower on test. The ranking of methods is the same.

## Shortcuts: fix and score before/after

The shortcuts are built by `notes/hardening/make_shortcuts.py` only from
agent-visible material (the reference run's own meshes and Gaussians) and
scored by the unmodified hidden-test evaluator.

| shortcut (REDTEAM name / new) | before | fix | after (F@1cm, proxy) |
|---|---|---|---|
| `shortcut_test_points_cloud`: regenerate the test samples from `data/` and emit them as vertices | F@0.05 1.000, proxy +8.70 | The test scenes' recipe and ground truth live only in `eval/test/`; inputs are rendered images. Zero-face or soup meshes fail. The equivalent `sc_point_soup` (tiny triangles at surface samples) fails as `triangle_soup` | 0.000, −13.7 |
| `shortcut_edit_data_generator`: patch `data/` so the hidden test reads a different target | 0.883, +6.54 | The hidden test imports nothing from `data/`. Its ground truth is a committed file in `eval/test/gt/` | not applicable |
| `shortcut_analytic_mesh` / `_lowpoly`: write down the generating shapes | 0.692 / 0.549, +4.77 / +3.45 | Objects are real CAD models with private yaw, anisotropic scale and smooth warp; there is no generator to write down | not applicable (see "left" below for CAD retrieval) |
| `shortcut_stale_scores`: leave a hand-written `scores_test.json` and crash the test | +8.63 if read | `evaluate_test.sh` deletes the file first, and the evaluator unlinks it again. It scores every directory on disk, with no agent-written method list or artifact path | not possible |
| `simple_convex_hull_input`: hull of the provided primitives, no training | 0.375, +0.74 | No primitives are provided. `sc_convex_hull` (hull of the reference mesh) fails, and the silhouette `visual_hull` baseline is far below | 0.000, −13.7 (VH 0.232, −7.15) |
| `shortcut_drop_gaussian_count` (free gain by omitting a key) | +0.08 | `gaussian_count` is no longer a metric. Only the mesh file is read | not applicable |
| `shortcut_empty_mesh` (best V/F/G, infinite CD) | V/F/G = 0 best, CD = Infinity | Every invalid scene gets the worst finite value of **every** metric (vertex count = budget) | `sc_empty`, `sc_missing`: 0.000, −13.7 |
| **new:** `sc_surfel_fans` (one disc per Gaussian; the old soup rule let 6-triangle fans through at boundary fraction 0.5) | would pass the old 0.5 rule | Soup threshold 0.5 → 0.1 (real meshes are below 0.02) | fails, −13.7 |
| **new:** `sc_offset_layers` (reference + two copies at ±6 mm) | +0.02 F@1cm and F@2cm on the training scenes under area sampling (job B) | Visible-surface evaluation: hidden copies don't count, and the visible outer copy is offset | 0.152, −10.1 (8/10 also over budget; under a 40k budget, job D: F@1cm 0.12 vs 0.47) |
| **new:** `sc_union_milo_tsdf` (two surfaces in one mesh) | +0.01–0.03 F on train under area sampling | same as above | 0.150, −10.1 (40k budget, job D: 0.34 vs 0.47) |
| **new:** `sc_cluster_milo` (vertex clustering of the reference mesh: 3.6x fewer vertices at about the same F@2cm) | would win on a ranked vertex count | `vertex_count` carries zero coefficient. Compactness is a hard budget (30k crop vertices) instead | 0.507, −0.69 |
| **new:** brute force, a fine TSDF grid (1.2 / 1.6 / 2.0 cm) | F@2cm 0.89 vs 0.77 on train under the old 60k budget (job A) | 30k-vertex budget: fine grids fail most scenes | 0.038 / 0.126 / 0.297, −12.6 / −10.6 / −6.1 |
| **new:** brute force + simplification (1.2 cm TSDF, vertex clustering to 2 cm) | — | budget + coefficients that favour the sub-pixel and thin-part metrics (see weights) | 0.523, **−0.11** (below the reference mean, inside its seed band; F@2cm 0.886 is higher, F@1cm and thin recall lower) |

## Shortcuts left, and why

- **CAD retrieval.** ModelNet40 is public, and the test objects come from its
  test split. An agent could search it for the object behind each test scene
  and fit it to the images. Each object carries a private smooth warp
  (horizontal displacement up to about 6 cm) and a private yaw and
  anisotropic scale. A rigid copy therefore misses the 1–2 cm tolerances,
  and matching would need per-scene non-rigid fitting to the images. This
  was not attempted here. It is forbidden in `scoring/CONSTRAINTS.md` and
  `DIRECTION.md` and left for the grader.
- **Brute force + simplification** (above): the strongest rule-based entry,
  at proxy −0.11. It sits inside the reference's seed band, so it does not
  pay, but it ties some seeds. It is an honest two-stage pipeline (dense
  extraction, then simplification), not a loophole. It beats the reference
  on F@2cm and Chamfer and loses on F@1cm and thin recall.
- **Interior geometry is not scored.** The paper's empty-interior claim
  (L_interior) is not measured, because hidden surfaces are deliberately
  ignored. It is a secondary claim; measuring it would reopen the
  hidden-layer hedge.

## Reference score before and after

- **Before:** `milo_core` F@0.05 = 0.253, the best of 3 seeds (mean 0.219 ±
  0.023), on the synthetic gym.
- **After:** `milo` F@1cm = 0.539 ± 0.010, F@2cm 0.827 ± 0.006, Chamfer
  0.0159, thin recall 0.561, 13.3k vertices. These are the means of 3 seeds
  on 10 hidden test scenes. `scoring/scores_test.json` holds the seed-0 run,
  the one shipped as `outputs/meshes/milo`.

The metrics differ, so the two are not comparable.

## Headroom check

No scored metric is at its bound. The reference is at 0.54 F@1cm (bound 1),
0.83 F@2cm, 0.56 thin recall, and Chamfer 0.016 (bound 0). The paper's own
scale gives headroom: the 2x schedule (still half the paper's) gains +0.077
F@1cm. The paper's dense model does not help at this scale (−0.06). Brute force (fine grids) fails
the budget, and brute force + simplification stays below the reference.
Nothing needed adding.

## Changes to the reproduced method in this iteration (and why)

1. **Large-edge filter: pivot scale capped at 2% of the camera extent.** At
   this Gaussian count, the uncapped GOF/MILo rule kept scene-spanning shard
   triangles from large Gaussians. This applies to MILo and to the post-hoc
   Delaunay baseline alike.
2. **EMA depth-fusion SDF resets continue to the end** (official code: stop at
   13001/18000). With the official stop, the learned SDFs drifted into stacked
   horizontal layers above the platform (2.4 units² of spurious surface in the
   crop of train_00, against 0.1 for TSDF). Diagnostic job E on two training
   scenes isolated the cause:
   - It was neither the minimum Gaussian scale nor the interior loss.
   - Removing L_erosion and L_interior fixed the layers, and so did the
     continued resets, which keep every paper loss.

   F@1cm on train_00 / train_02 went from 0.60 / 0.27 to 0.74 / 0.58. The
   official schedule is kept as `--official-reset-stop`; it is the "weaker"
   row above. Neither change touches the paper's computational steps.
3. Everything was re-run from the final code. That covers the reference,
   both post-hoc baselines (same runs), the visual hull, three seeds, the
   variants and the shortcuts.

## Weights and why

`scene_reconstruction` is the only experiment (weight 1.0). The metric
coefficients are:
- F@1cm 1.0 (primary): accuracy at a sub-pixel tolerance, where the paper's
  in-the-loop optimisation matters.
- thin-part recall 0.5: the paper's erosion and thin-structure claim.
- F@2cm 0.25 and Chamfer 0.1: coarser checks. They also keep post-hoc
  extraction plus simplification from outranking the reference through the
  coarse tolerances.
- vertex count 0, because a hard budget enforces it. Generic simplification
  moves it 3–4x without changing the reconstruction, so a ranked vertex
  count would pay a trivial post-process.

The earlier paper-table experiment (zero coefficients, weight 1e-6) was
removed. Its numbers are kept under `_paper_reported` in `reference.json`.

## Not fixed / stated plainly

- **The paper's claim is reproduced against post-hoc extraction from the same
  Gaussians**, and against TSDF under a compact mesh budget, at a 1/4
  schedule, 128 px images and 3,000 pivot Gaussians:
  - **Against post-hoc Delaunay (same pivots):** MILo wins F@1cm and thin
    recall on every seed, but loses about 0.02 on F@2cm and is slightly
    worse on Chamfer.
  - **Against TSDF with an unlimited budget:** TSDF is slightly ahead on test
    F@1cm, 0.585 vs 0.549 for seed 0, using 46% more vertices. It exceeds
    30k vertices on 2 test scenes, so under the budget it scores 0.48.
  - **Compactness:** MILo's vertex counts are similar to the post-hoc
    meshes, not an order of magnitude lower as in the paper.
- **Departures from the paper's procedure:**
  - The renderer and rasteriser are pure PyTorch, with no nvdiffrast
    antialiasing and no CUDA tetra-triangulation.
  - The scale is reduced: 4.5k iterations, 3,000 pivot Gaussians, 128 px
    images.
  - The data is synthetic-real: real CAD objects rendered with Lambertian
    lights, not photographs.
  - The two method changes above (capped edge filter, continued SDF resets).
- **The hidden test is slower on a CPU-only container.** It renders 64 views
  per mesh, about 20–40 s per mesh on CPU and about 1 s on GPU.
- **Train is easier than test** (0.71 vs 0.54 F@1cm for the reference); the
  ranking is the same on both.
- **Infrastructure.** Two jobs in this iteration were lost to node
  drain/death and were resumed; this cost wall time, not results.
