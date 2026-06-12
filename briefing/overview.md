# Overview

MILO is a mesh-in-the-loop Gaussian splatting method for surface
reconstruction. It derives tetrahedral surface extraction sites from Gaussian
primitives, extracts a differentiable mesh during optimization, and regularizes
the volumetric and surface representations to agree.

This workspace contains the official MILo source tree and a compact synthetic
benchmark that exercises a scaled mesh-loop reconstruction task. The current
verified scores are from the scaled synthetic benchmark. A compute-container
smoke test also executes the official MILo functional mesh path and verifies
nonzero gradients through the extracted mesh.
