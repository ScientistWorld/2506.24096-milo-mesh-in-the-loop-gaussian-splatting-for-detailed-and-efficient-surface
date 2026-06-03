# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
# Method

MILO integrates mesh extraction into Gaussian-splat optimization instead of
extracting a mesh only after training. The official source release is cloned in
`method/MILo`.

The core computation is:

1. Select Gaussian primitives likely to lie near the surface.
2. Spawn nine Delaunay pivots per selected Gaussian: eight scaled/rotated box
   corners and the Gaussian center.
3. Compute a Delaunay tetrahedralization over those pivots.
4. Maintain one learnable SDF value per pivot.
5. Extract a mesh every optimization step with differentiable marching
   tetrahedra.
6. Backpropagate surface consistency and regularization losses through the
   extracted mesh to the Gaussian parameters and SDF values.

The scaled implementation in `method/milo_core/synthetic_milo.py` preserves
these algorithmic steps on a synthetic surface. It optimizes Gaussian centers
and pivot SDF values while periodically rebuilding Delaunay connectivity, then
writes mesh artifacts for method-independent evaluation.
