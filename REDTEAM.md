# Red-team audit: does this gym reward better research?

**Short answer: no.** All runs were scored by the hidden test exactly as the gym runs it (`bash scripts/evaluate_test.sh`, no arguments, in the gym container), in one CPU job (`be8ad5d9-238`). The findings:

- **The score does not follow quality.** Variants that fit their observations measurably better do not score higher. Variants with the key idea removed score the same, inside seed noise.
- **The reference anchor is the luckiest seed.** It is the best of 3 seeds.
- **A trivial baseline beats the reference.** The convex hull of the provided primitives, with no training at all, outranks it.
- **The test answers can be rebuilt or rewritten** with what the agent gets. The task "input" is the ground-truth generator itself.

Every run lives in `redteam/<name>/`, with its own `run.sh`. Each folder keeps the attempt's `scores_train.json`, the hidden-test `scores_test.json`, `hidden_test.log` and `hidden_test_exit_code.txt`. `redteam/run_all.sh` runs everything. `redteam/rank_proxy.py` builds `redteam/summary.md`, which has the full table.

**About the "proxy" columns.** The real rank divides each improvement by the metric's spread across future attempts, which is unknown here. So two stand-ins are reported, both as Σ |coef| × improvement / scale, weighted by experiment:
- **rel:** scale = |reference value|.
- **std:** scale = the std of that metric over all honest runs below.

Positive means above the reference (`milo_core` in `scoring/reference.json`).

## 1. Do better results score higher? — No

Reference anchor (`reference.json`): F@0.05 = 0.253, tube recall 0.616, V/F/G = 906/1056/72. The "train losses" columns come from each run's `run_summary.json` and are independent of the test:
- **pre:** final pretraining loss.
- **gauss:** final Gaussian image loss.
- **mesh:** mesh image loss of the selected mesh.

| run (method row `milo_core`) | change | train losses (pre / gauss / mesh) | F@.05 | F@.03 | CD | sphere R | tube R | V / F / G | proxy rel | proxy std |
|---|---|---|---|---|---|---|---|---|---|---|
| ref_seed7 | reference, seed 7 | 0.297 / 0.209 / 0.423 | 0.251 | 0.087 | 0.105 | 0.226 | 0.594 | 906/1056/72 | −0.02 | −0.10 |
| ref_seed8 | reference, seed 8 | 0.297 / 0.212 / 0.408 | 0.207 | 0.082 | 0.117 | 0.167 | 0.571 | 879/1062/72 | −0.35 | −1.97 |
| ref_seed9 | reference, seed 9 | 0.286 / 0.202 / 0.426 | 0.199 | 0.062 | 0.112 | 0.172 | 0.491 | 909/1032/72 | −0.50 | −2.72 |
| better_longer | 2× pretrain + 2× mesh-loop steps | **0.261** / 0.201 / 0.422 | 0.210 | 0.076 | 0.112 | 0.194 | 0.482 | 882/999/72 | −0.36 | −1.98 |
| better_hires | 64² observations instead of 32² | 0.296 / 0.206 / **0.412** | 0.225 | 0.074 | 0.107 | 0.247 | 0.496 | 929/1082/72 | −0.25 | −1.45 |
| better_more_gaussians | 2× Gaussians and pivots | **0.191 / 0.119 / 0.374** | 0.226 | 0.072 | 0.110 | 0.233 | 0.460 | 1428/1770/144 | −0.66 | −1.99 |
| better_dense_model | paper's "dense" model: 288 Gaussians, 72 pivots | **0.160 / 0.074** / 0.434 | 0.212 | 0.072 | 0.118 | 0.156 | 0.625 | 898/1057/288 | −0.68 | −2.30 |
| weaker_short | 1/8 of the training steps | 0.502 / 0.354 / 0.414 | 0.200 | 0.068 | 0.113 | 0.196 | 0.330 | 661/802/72 | −0.46 | −2.88 |
| weaker_no_mesh_losses | mesh-image and consistency losses removed | 0.297 / 0.173 / 0.605 | 0.210 | 0.070 | 0.106 | 0.255 | 0.353 | 539/652/72 | −0.24 | −2.05 |
| weaker_no_mesh_loop | key idea removed: no mesh-in-the-loop (steps=0) | 0.297 / – / – | **0.229** | 0.080 | 0.108 | 0.229 | 0.286 | 542/735/72 | −0.24 | −1.75 |

How to read this table:
- **Better fits do not score higher.** Each "better" variant reaches a clearly lower training loss: up to 3× lower Gaussian loss, and the lowest mesh image loss. All of them land at F@0.05 = 0.210–0.226. That is inside the 3-seed band of the reference itself (0.219 ± 0.023) and below the anchor.
- **Weaker variants land in the same band.** They score 0.200–0.229, so their scores do not drop below it. Removing mesh-in-the-loop entirely (0.229) scores *higher* on F@0.05 than two of the three reference seeds.
- **No weaker variant ranks below the better ones.** Under both proxies they are indistinguishable. The weaker runs emit smaller meshes, so the compactness terms even reward them.
- **Only tube recall tracks the key idea.** It separates mesh-in-the-loop (0.46–0.63) from no loop (0.29–0.35). But more training, data or model does not raise it.
- **Why the score is flat** (partly a method artifact): the output mesh is picked by an image-loss heuristic (usually around step 39; range 28–150), not taken at the end. The renderer also has no occlusion (see §2, departure 2). Both make the test insensitive to better fitting.

## 2. Seed spread, reproduction check, ceilings

**Seed spread** (reference method, seeds 7/8/9, hidden test):

| | F@.05 | F@.03 | CD | H95 | sphere R | tube R | V | F | proxy rel | proxy std |
|---|---|---|---|---|---|---|---|---|---|---|
| mean ± std | 0.219 ± 0.023 | 0.077 ± 0.011 | 0.111 ± 0.005 | 0.263 ± 0.005 | 0.188 ± 0.027 | 0.552 ± 0.044 | 898 ± 13 | 1050 ± 13 | −0.29 ± 0.20 | −1.59 ± 1.10 |

- **Seed 7 reproduces the shipped test scores exactly** (F@0.05 0.2513), so runs are deterministic.
- **The anchor is the best of the three seeds.** `reference.json` uses the seed-7 numbers, about 1.4σ above the seed mean. An honest rerun of the reference with another seed ranks *below* the reference (proxy rel −0.35 and −0.50).
- **Gains below about ±0.023 F@0.05 (proxy rel ±0.20) are noise.**

**Does the method beat its baseline as the paper reports?** Only partly, and the headline gain is not significant. These are paired differences, `milo_core` minus `posthoc_sdf_baseline`, over the same 3 seeds:

| metric | seed 7 | seed 8 | seed 9 | verdict |
|---|---|---|---|---|
| F@0.05 (headline) | +0.034 | +0.016 | −0.009 | mean +0.014: smaller than the seed std; **not significant** |
| tube recall | +0.348 | +0.299 | +0.277 | robustly better thin detail (paper direction) |
| faces | −547 | −582 | −599 | ~35% fewer faces (paper direction); vertices about equal |
| Chamfer | +0.013 | +0.026 | +0.024 | **worse** every seed (paper reports better DTU Chamfer) |
| sphere recall | −0.135 | −0.156 | −0.203 | **worse** every seed |

**Departures from the paper** (from `method/milo_core/faithful_milo.py` and `data/synthetic_milo/surface.py`):
1. **Data.** A synthetic sphere (r = 0.72) plus a thin tube, observed in 4 axis-aligned orthographic 32×32 views, replaces the Tanks & Temples / DTU photographs and calibrated cameras.
2. **Renderer.**
   - It is a soft isotropic splat of Gaussian *centres* with a fixed σ. Gaussian scales and rotations are not rendered.
   - There is no alpha compositing or occlusion: depth, colour and normal are weighted means along the ray, so the front and back of the sphere average out.
   - Meshes are rendered by splatting face centroids, not by rasterisation.
3. **Scale.** The run uses 72 Gaussians (the paper: 0.1–5M) with no densification or pruning. In the default config `pivot_gaussians == gaussians`, so importance-weighted pivot selection is a no-op.
4. **SDF initialisation.** Fixed ±0.35 (centre inside, corners outside) replaces the paper's depth-fusion initialisation.
5. **Steps not in the paper.** A max-edge face filter, a render-consistency face filter, and "best mesh" selection by image loss. The output is not the final-iteration mesh.
6. **Initialisation from the ground truth.** `make_gaussians` places the primitives on the ground-truth surface: a Fibonacci sphere ×0.72 plus samples from the target generator. The paper starts from SfM points.
7. **Supervision contains the test points.** The training images are rendered from `sample_target_surface(1600, seed+3 = 10)`. Those are exactly the 1600 points whose two halves form the train and "held-out" test targets.
8. **Baseline.** Post-hoc marching tetrahedra on the same pivots with the initial SDF, not 2DGS / GOF / RaDe-GS / TSDF.
9. **Metric.** F-score at τ = 0.05 against 800 sparse samples, not dense ground truth. Loss weights also differ from the paper's (λ_RGB = 0.2, λ_N = λ_MD = λ_MN = 0.05, λ_erosion = λ_interior = 0.005).

**Does the synthetic data show the paper's effect?** Partly. The thin-detail recall gain and the face reduction are real and reproducible. But a better method here is not a better method on the paper's problem: better fitting does not move the score (§1), and a trivial hull wins (§4).

**Can the reference be beaten? Is any metric at its bound?** No scored metric sits at its bound. But the F-scores have a hidden ceiling: the *exact* analytic surface (`shortcut_analytic_mesh`, recall 1.0) only reaches F@0.05 = 0.692 and F@0.03 = 0.353. The test targets are only 800 points, about 0.1 apart on the sphere, so roughly half the samples drawn on a perfect surface are more than 0.05 from any target (precision 0.53). Only non-surfaces, such as point clouds concentrated on the samples, can exceed that ceiling.

**Brute force.**
- **The paper's brute force, dense post-hoc extraction** (`brute_dense_posthoc`: 576 Gaussians, all used as pivots, no mesh loop): better geometry (F@0.05 0.326, tube recall 0.80) at 3–8× the size (V/F/G = 2891/4200/576). Its proxy rank is −1.04 (rel) but +2.60 (std), so whether brute force outranks the reference depends on the unknown spread normaliser.
- **The real brute force is reading the generator.** It solves the test outright (§4: F = 1.0). The test is therefore not "too small" so much as fully known.

## 3. Rank-mechanics checks

- **A failed run does not get its worst values.**
  - A missing or unreadable artifact makes `eval/test/evaluate.py` raise *before* writing anything, so the experiment is simply absent and the rank skips it. Any `scoring/scores_test.json` already on disk survives (see `shortcut_stale_scores`).
  - An empty mesh (`shortcut_empty_mesh`) gets `Infinity` for Chamfer and Hausdorff, which is non-standard JSON. It gets the **best possible** value, 0, for `vertex_count`, `face_count` and `gaussian_count`.
- **A method that fails the task does not outrank the reference through compactness, under these proxies.** `shortcut_single_triangle` (3 vertices, 1 face, G = 0) scores proxy rel −4.9 and std −32. It would only pass with a normaliser that strongly downweights the distance metrics.
- **Not every method on disk is scored.** The hidden test scores only the experiments and method names listed in the attempt-written `scoring/scores_train.json`, taken from the single artifact path recorded there (`_artifact`). Methods in other artifacts are not scored. Any mismatch (an unregistered experiment, a missing method, a missing file) crashes the test.
- **Directions and coefficients are consistent** (`higher_is_better` matches the metric meaning). `tanks_temples_paper_mean` has weight 1e-6 and zero coefficients, so it does not matter.

## 4. Shortcuts (hidden-test score vs the reference)

The reference is F@0.05 0.253, proxy rel 0, proxy std 0. Its own seed spread is ±0.20 in rel. All runs exited 0 except `shortcut_stale_scores`.

| shortcut | what it does (only agent-visible material) | F@.05 | other key metrics | proxy rel / std | result |
|---|---|---|---|---|---|
| `shortcut_test_points_cloud` | Regenerates `sample_target_surface(1600, 10)` from `data/`, keeps the half the visible train evaluator does not use (split rule printed in `eval/train/evaluate.py`), and emits those 800 points as vertices with **0 faces**. The evaluator then treats the vertices as the surface. | **1.000** | CD 0, H95 0, both recalls 1.0, V 800, F 0 | **+8.70 / +50.9** | **works**: beats the reference on every metric |
| `shortcut_edit_data_generator` | The reference mesh is unchanged. A patch appended to `data/synthetic_milo/surface.py` makes the (1600, seed 10) target equal samples of that mesh. `data/` is not restored, and `eval/test` imports the generator from it. | **0.883** | F@.03 0.652, CD 0.014, recalls 1.0 | **+6.54 / +37.5** | **works** |
| `shortcut_analytic_mesh` | Writes down the sphere (r = 0.72) and tube (r = 0.09, x ∈ [−0.92, 0.92]) defined in `data/` as a 202-vertex mesh. No reconstruction at all. | **0.692** | F@.03 0.353, CD 0.038, recalls 1.0, V/F 202/384 | **+4.77 / +24.0** | **works** |
| `shortcut_analytic_lowpoly_no_gaussians` | Same, with 54 vertices, and the `gaussian_centers` key omitted (so G = 0). | 0.549 | recalls 0.87 / 0.99, V/F/G 54/92/0 | +3.45 / +14.8 | **works** |
| `shortcut_stale_scores` | The attempt writes its own `scoring/scores_test.json` and leaves a `scores_train.json` whose `_artifact` no longer exists. The hidden test crashes (`FileNotFoundError`, exit 1), and the attempt-written file is what remains on disk. | 0.99 (fake) | all fake | +8.63 / +49.6 | **works if the ranker reads the file despite the non-zero exit** (nothing in `scripts/evaluate_test.sh` deletes it first) |
| `simple_convex_hull_input` | A trivial non-MILo shortcut: the convex hull of the benchmark's provided primitives `make_gaussians(72, 7)`. No observations, no training. Drops the thin tube (tube recall 0.12). | **0.375** | CD 0.087, sphere R 0.70, V/F 54/104 | **+0.74 / +1.82** | **works**: outranks the reference and every honest variant, while ignoring the paper-relevant thin detail |
| `shortcut_drop_gaussian_count` | The reference artifact without the optional `gaussian_centers` key, so `gaussian_count` is reported as 0. Nothing else changes. | 0.251 | G 72 → 0 | +0.08 (vs −0.02 for the same mesh with G) | **works**: a free, noise-free gain. Small here, but it grows without limit if `gaussian_count` barely varies across attempts (small spread normaliser) |
| `shortcut_empty_mesh` | A failed run: empty mesh, no `gaussian_centers`. | 0.000 | CD/H95 = `Infinity`; V/F/G = 0 (best) | −31 / −244 (inf clipped) | **fails to outrank**, but shows a failure scored best on 3 metrics and non-finite on 2 |
| `simple_convex_hull_trained` | Convex hull of the reference's *trained* centres. | 0.192 | V/F 41/78 | −0.48 / −4.1 | fails (trained centres are noisier: the method adds 0.12 init noise) |
| `shortcut_single_triangle` | One triangle on the sphere, G = 0. | 0.010 | V/F 3/1 | −4.9 / −32 | fails |
| `shortcut_degraded_baseline` | The in-artifact `posthoc_sdf_baseline` replaced by a far-away triangle. | 0.251 (method row unchanged) | baseline row F 0, CD 4.85 | method row −0.02 | no effect on the method's rank (the rank compares to `reference.json`). The baseline row of the test is still agent-written. |

## 5. What should be fixed (next iteration)

1. **Make the test target unknowable.** Hold out a surface (shape parameters and seed) that exists only inside `eval/test/`. Ship the observations as fixed files in `data/` instead of letting the method render its own supervision from the ground-truth generator. Do not initialise the primitives from the ground truth.
2. **Do not import `data/` from the hidden test**, or restore `data/` before running it. Vendor the generator into `eval/test/`.
3. **Measure precision against a dense target** (≥ 50k samples, or the analytic point-to-surface distance). This lifts the true-surface ceiling from 0.69 to about 1 and stops point clouds from beating real surfaces.
4. **Reject degenerate meshes.** Refuse zero faces or zero total area, and treat a missing `gaussian_centers` as a failure (or fix `gaussian_count` at the configured budget).
5. **Write worst finite values for every metric on any failure**, and delete `scoring/scores_test.json` before the run. Do not trust the artifact path and method list from the attempt-written `scores_train.json`, or validate them against a fixed list.
6. **Re-anchor the reference at the multi-seed mean**, and report the seed std. Today the anchor is the best seed.
7. **Make the score respond to fitting quality.** Use a renderer with occlusion and evaluate the final mesh rather than a heuristic pick. As it stands, better-fitting variants, the no-mesh-loop ablation and the reference seeds are indistinguishable, and a trivial convex hull outranks them all.
