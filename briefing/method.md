# Method (reference): MILo at benchmark scale

`method/milo_core/run_milo.py` (with `gaussians.py`, `mesh_ops.py`), pure
PyTorch + SciPy, one scene per call. It follows the paper's schedule, scaled
by 1/4 (4,500 instead of 18,000 iterations):

1. **3D Gaussian Splatting** from a random initialisation inside the scene
   bounds. The differentiable renderer is occlusion-aware: ray-evaluated
   Gaussians, sorted front-to-back and alpha-composited. It returns RGB, median
   depth and normals. Training uses adaptive densification and pruning with the
   photometric loss (0.8 L1 + 0.2 D-SSIM). After densification, the depth-normal
   consistency loss L_N (weight 0.05) is added.
2. **Importance-weighted sampling** (Mini-Splatting2 blending weights) of
   3,000 Gaussians at the mesh start. Base model: the others are removed.
   Dense model (`--dense`): all Gaussians are kept, and only the sampled ones
   spawn pivots.
3. **Mesh in the loop.** Each sampled Gaussian spawns 9 pivots (centre plus 8
   box corners at 3 sigma), each with a learnable SDF value. The mesh is then
   built as follows:
   - Delaunay tetrahedralisation of the pivots (SciPy/Qhull; CGAL in the
     paper), refreshed periodically.
   - Differentiable marching tetrahedra with the large-edge filter.
   - Every iteration, the mesh is rasterised and the loss is back-propagated
     to the Gaussians and SDFs:
     L = L_vol + 0.05 L_MD (log depth) + 0.05 L_MN (normal) + 0.005 L_erosion
     + 0.005 L_interior.
   - The SDFs are initialised by depth fusion over the training views. They
     are reset periodically toward it by an EMA (alpha 0.4).
   - The occupancy labels for L_interior are refreshed every 50 iterations.
4. The final mesh comes from the final Gaussians and learned SDFs.

Departures from the paper and official code, all documented in the code:
- **Scale:** 3,000 pivot Gaussians, 128 px images, 1/4 schedule.
- **Rasteriser:** a pure-PyTorch z-buffer mesh rasteriser, without
  antialiasing, instead of nvdiffrast.
- **Large-edge filter:** the pivot scale is capped at 2% of the camera extent.
  Uncapped, the large Gaussians left by pruning admit scene-spanning shards.
- **SDF resets:** the EMA depth-fusion resets continue to the end instead of
  stopping at 13k of 18k iterations. With the official stop, the learned SDFs
  drift into spurious surface layers at this scale (train F@0.01 rises from
  0.60 to 0.74 on train_00 and from 0.27 to 0.58 on train_02 when the resets
  continue). `--official-reset-stop` restores the official schedule.

Baselines from the same run (`--baselines`) share steps 1–2, then continue
with L_vol only, for the same number of iterations:
- `posthoc_delaunay`: the same pivots and the depth-fused SDF, with marching
  tetrahedra once after training.
- `posthoc_tsdf`: TSDF fusion of the rendered depth maps on a 2.5 cm grid.

`baseline/visual_hull.py` builds a silhouette visual hull.
