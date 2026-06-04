# Direction

Work within compact surface reconstruction from Gaussian primitive
representations. Improvements should preserve the same problem family:
constructing an explicit surface from localized 3D primitives while allowing the
surface representation to influence optimization.

Do not replace the task with a generic model that directly regresses mesh
vertices from the target samples. Such a surrogate would not test the paper's
claim that coupling the primitive representation with explicit surface
extraction improves reconstruction quality and compactness.
