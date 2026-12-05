# Overview

Paper: MILo, Mesh-In-the-Loop Gaussian Splatting for Detailed and Efficient
Surface Reconstruction (Guédon, Gomez et al., SIGGRAPH Asia 2025,
arXiv 2506.24096). MILo extracts a mesh from the 3D Gaussians at every training
iteration and back-propagates mesh-based losses to the Gaussians. The paper
claims more accurate meshes with far fewer vertices than post-hoc extraction,
and better thin structures.

This gym reproduces the claim at benchmark scale. There are 14 calibrated
multi-view scenes of warped ModelNet40 objects on a textured platform: 4 for
training, with visible ground truth, and 10 for testing, with hidden ground
truth. The reference is a pure-PyTorch re-implementation of MILo
(`method/milo_core/`). The baselines are post-hoc mesh extraction from the same
Gaussians (Delaunay pivots with a depth-fused SDF, and TSDF fusion on a grid)
and a silhouette visual hull. Scoring is surface F-score at sub-pixel and
pixel tolerance, Chamfer distance and thin-part recall of the visible surface,
under a hard mesh-size budget.
