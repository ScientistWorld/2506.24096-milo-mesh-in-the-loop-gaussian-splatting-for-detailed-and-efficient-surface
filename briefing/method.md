# Method

MILO integrates mesh extraction into Gaussian-splat optimization instead of
extracting a mesh only after training. The official source release is available
at `https://github.com/Anttwo/MILo`; this workspace includes that source under
`method/official_milo/`.

The paper's computation selects surface-relevant Gaussian primitives, creates
localized tetrahedralization sites from their parameters, estimates per-site
SDF values, extracts a mesh with differentiable marching tetrahedra, and feeds
mesh-derived regularization back into the Gaussian optimization.

The older scaled implementation in `method/milo_core/synthetic_milo.py` runs a
small synthetic mesh-loop benchmark. It preserves some identifiable pieces of
the paper's surface-extraction computation, but it omits full image-based
Gaussian-splat training and the paper's rendered mesh consistency losses. It is
therefore useful as a lightweight benchmark scaffold, not as sufficient
evidence for the paper's full `core_claim`.

The current pushed-forward reproduction attempt is
`method/milo_core/image_milo.py`. It is still scaled to synthetic orthographic
depth/opacity observations, but it moves the training signal back to rendered
observations rather than direct target-surface distances. It first optimizes a
compact Gaussian primitive set against the synthetic observations, then runs
the mesh-in-the-loop phase with nine pivots per Gaussian, Delaunay
tetrahedralization, trainable SDF values, differentiable marching tetrahedra,
and rendered mesh/Gaussian consistency losses. The submitted CPU test job must
finish and produce improving scores before this can justify `core_claim`.
