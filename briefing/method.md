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
