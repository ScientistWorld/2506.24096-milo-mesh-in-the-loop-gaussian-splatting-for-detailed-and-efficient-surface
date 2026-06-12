# Experiments

## synthetic_surface_reconstruction

This experiment checks whether a method can reconstruct a surface containing
both smooth regions and thin structures while keeping the extracted mesh
compact. Its headline metric is F-score at the paper-style reconstruction
tolerance, with Chamfer/Hausdorff retained as secondary geometry checks and
representation-size constraints used to test the accuracy-versus-compactness
trade-off.

The reference values for this experiment are synthetic calibration targets for
the scaled runnable benchmark; paper-reported numbers are contextual anchors for
metric selection and are recorded separately in `reference.json`.
