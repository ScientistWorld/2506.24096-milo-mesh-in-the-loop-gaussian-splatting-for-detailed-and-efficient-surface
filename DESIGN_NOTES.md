# Design notes (final)

- **Why visible-surface scoring.** With area sampling, a mesh plus offset or
  duplicate copies of itself, or the union of two reconstructions, scored
  about +0.02 F above the reference on train (job B). Scoring only what an
  evaluation rig sees, which is how the ground truth was built, removes that
  hedge.
- **Why a hard vertex budget with zero ranking weight on `vertex_count`.**
  Vertex clustering of the reference mesh cuts vertices 3–4x at the same F@2cm
  (job B, test `sc_cluster_milo`), so a ranked vertex count would pay a
  trivial post-process. The budget (30k crop vertices) keeps the paper's
  compactness constraint and rules out dense brute-force grids.
- **Why F@1cm is primary and F@2cm / Chamfer weigh little.** Post-hoc
  extraction from a fine grid followed by simplification is competitive at
  the coarse tolerance and loses at the sub-pixel tolerance and on thin parts.
  Those are the paper's emphasis (detail, erosion of thin structures).
- **Why private warps.** The test objects come from a public dataset; the
  warps stop a rigid retrieved CAD model from matching at 1–2 cm.
- **Soup rule 0.1.** Disc fans of Gaussians pass at a boundary-edge fraction of
  0.5; real meshes here are below 0.02.
