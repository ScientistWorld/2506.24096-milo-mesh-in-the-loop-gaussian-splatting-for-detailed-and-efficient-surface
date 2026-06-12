# Experiments

## synthetic_surface_reconstruction

This experiment checks whether a method can reconstruct a surface containing
both smooth regions and thin structures while keeping the extracted mesh
compact. Its headline metric is F-score at the paper-style reconstruction
tolerance, with Chamfer/Hausdorff retained as secondary geometry checks and
representation-size constraints used to test the accuracy-versus-compactness
trade-off.

## synthetic_surface_reconstruction_shifted

This experiment checks whether the same reconstruction claim holds under a
different deterministic surface sampling condition and a slightly larger target
sample. It is included to reduce overfitting to the default synthetic setting
while preserving the same F-score headline metric, secondary geometry checks,
and compactness measurements.
