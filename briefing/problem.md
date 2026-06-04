# Problem

Reconstruct a compact, accurate triangle mesh for a 3D scene represented by a
set of Gaussian primitives. The benchmark focuses on geometry: the output must
contain mesh vertices and faces that approximate a target surface while keeping
mesh complexity low enough for downstream use.

The runnable scaled task uses a deterministic synthetic surface with both a
smooth body and a thin tubular detail. A method receives the benchmark
configuration and must write mesh artifacts in the expected output format.
Success is measured by geometric agreement with held-out target surface samples
and by representation size.
