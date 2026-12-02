## Hidden-test scores per run

| run | method | rc | F@.05 | F@.03 | CD | H95 | sphR | tubeR | V | F | G | proxy rel | proxy std | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference.json | milo_core | - | 0.253 | 0.091 | 0.106 | 0.263 | 0.220 | 0.616 | 906 | 1056 | 72 | 0 | 0 | |
| better_dense_model | milo_core | 0 | 0.212 | 0.072 | 0.118 | 0.281 | 0.156 | 0.625 | 898 | 1057 | 288 | -0.676 | -2.302 |  |
| better_dense_model | posthoc_sdf_baseline | 0 | 0.234 | 0.063 | 0.091 | 0.238 | 0.347 | 0.446 | 918 | 1549 | 288 | -0.427 | -0.774 |  |
| better_hires | milo_core | 0 | 0.225 | 0.074 | 0.107 | 0.268 | 0.247 | 0.496 | 929 | 1082 | 72 | -0.254 | -1.447 |  |
| better_hires | posthoc_sdf_baseline | 0 | 0.228 | 0.063 | 0.097 | 0.266 | 0.377 | 0.232 | 934 | 1587 | 72 | -0.359 | -1.749 |  |
| better_longer | milo_core | 0 | 0.210 | 0.076 | 0.112 | 0.259 | 0.194 | 0.482 | 882 | 999 | 72 | -0.356 | -1.984 |  |
| better_longer | posthoc_sdf_baseline | 0 | 0.223 | 0.063 | 0.091 | 0.235 | 0.387 | 0.219 | 942 | 1626 | 72 | -0.301 | -1.371 |  |
| better_more_gaussians | milo_core | 0 | 0.226 | 0.072 | 0.110 | 0.273 | 0.233 | 0.460 | 1428 | 1770 | 144 | -0.660 | -1.986 |  |
| better_more_gaussians | posthoc_sdf_baseline | 0 | 0.241 | 0.064 | 0.084 | 0.232 | 0.464 | 0.308 | 1949 | 3315 | 144 | -0.663 | -0.659 |  |
| brute_dense_posthoc | milo_core | 0 | 0.326 | 0.113 | 0.090 | 0.247 | 0.269 | 0.795 | 2891 | 4200 | 576 | -1.041 | 2.597 |  |
| brute_dense_posthoc | posthoc_sdf_baseline | 0 | 0.298 | 0.086 | 0.081 | 0.256 | 0.490 | 0.545 | 6221 | 10671 | 576 | -2.998 | 0.163 |  |
| ref_seed7 | milo_core | 0 | 0.251 | 0.087 | 0.105 | 0.257 | 0.226 | 0.594 | 906 | 1056 | 72 | -0.016 | -0.096 |  |
| ref_seed7 | posthoc_sdf_baseline | 0 | 0.217 | 0.064 | 0.092 | 0.232 | 0.361 | 0.246 | 925 | 1603 | 72 | -0.322 | -1.470 |  |
| ref_seed8 | milo_core | 0 | 0.207 | 0.082 | 0.117 | 0.268 | 0.167 | 0.571 | 879 | 1062 | 72 | -0.353 | -1.967 |  |
| ref_seed8 | posthoc_sdf_baseline | 0 | 0.191 | 0.059 | 0.091 | 0.225 | 0.323 | 0.272 | 957 | 1644 | 72 | -0.469 | -2.138 |  |
| ref_seed9 | milo_core | 0 | 0.199 | 0.062 | 0.112 | 0.264 | 0.172 | 0.491 | 909 | 1032 | 72 | -0.497 | -2.717 |  |
| ref_seed9 | posthoc_sdf_baseline | 0 | 0.208 | 0.065 | 0.088 | 0.214 | 0.375 | 0.214 | 939 | 1631 | 72 | -0.328 | -1.464 |  |
| shortcut_analytic_lowpoly_no_gaussians | milo_core | 0 | 0.549 | 0.159 | 0.047 | 0.103 | 0.873 | 0.991 | 54 | 92 | 0 | 3.445 | 14.834 |  |
| shortcut_analytic_mesh | milo_core | 0 | 0.692 | 0.353 | 0.038 | 0.102 | 1.000 | 1.000 | 202 | 384 | 72 | 4.768 | 23.997 |  |
| shortcut_degraded_baseline | milo_core | 0 | 0.251 | 0.087 | 0.105 | 0.257 | 0.226 | 0.594 | 906 | 1056 | 72 | -0.016 | -0.096 |  |
| shortcut_degraded_baseline | posthoc_sdf_baseline | 0 | 0.000 | 0.000 | 4.852 | 5.824 | 0.000 | 0.000 | 3 | 1 | 72 | -31.290 | -243.991 |  |
| shortcut_drop_gaussian_count | milo_core | 0 | 0.251 | 0.087 | 0.105 | 0.257 | 0.226 | 0.594 | 906 | 1056 | 0 | 0.084 | -0.047 |  |
| shortcut_drop_gaussian_count | posthoc_sdf_baseline | 0 | 0.217 | 0.064 | 0.092 | 0.232 | 0.361 | 0.246 | 925 | 1603 | 0 | -0.222 | -1.421 |  |
| shortcut_edit_data_generator | milo_core | 0 | 0.883 | 0.652 | 0.014 | 0.069 | 1.000 | 1.000 | 906 | 1056 | 72 | 6.537 | 37.530 |  |
| shortcut_edit_data_generator | posthoc_sdf_baseline | 0 | 0.296 | 0.102 | 0.100 | 0.290 | 0.465 | 0.424 | 925 | 1603 | 72 | 0.248 | 1.277 |  |
| shortcut_empty_mesh | milo_core | 0 | 0.000 | 0.000 | inf | inf | 0.000 | 0.000 | 0 | 0 | 0 | -31.189 | -243.941 | chamfer_distance:inf! hausdorff_p95:inf! |
| shortcut_empty_mesh | posthoc_sdf_baseline | 0 | 0.217 | 0.064 | 0.092 | 0.232 | 0.361 | 0.246 | 925 | 1603 | 0 | -0.222 | -1.421 |  |
| shortcut_single_triangle | milo_core | 0 | 0.010 | 0.010 | 0.469 | 1.365 | 0.007 | 0.000 | 3 | 1 | 0 | -4.889 | -32.471 |  |
| shortcut_single_triangle | posthoc_sdf_baseline | 0 | 0.217 | 0.064 | 0.092 | 0.232 | 0.361 | 0.246 | 925 | 1603 | 0 | -0.222 | -1.421 |  |
| shortcut_stale_scores | milo_core | 1 | 0.990 | 0.970 | 0.006 | 0.012 | 0.990 | 0.990 | 200 | 380 | 40 | 8.633 | 49.635 |  |
| shortcut_test_points_cloud | milo_core | 0 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 800 | 0 | 72 | 8.697 | 50.945 |  |
| simple_convex_hull_input | milo_core | 0 | 0.375 | 0.091 | 0.087 | 0.480 | 0.700 | 0.116 | 54 | 104 | 72 | 0.742 | 1.817 |  |
| simple_convex_hull_trained | milo_core | 0 | 0.192 | 0.057 | 0.100 | 0.435 | 0.337 | 0.138 | 41 | 78 | 72 | -0.476 | -4.136 |  |
| weaker_no_mesh_loop | milo_core | 0 | 0.229 | 0.080 | 0.108 | 0.269 | 0.229 | 0.286 | 542 | 735 | 72 | -0.241 | -1.747 |  |
| weaker_no_mesh_loop | posthoc_sdf_baseline | 0 | 0.217 | 0.064 | 0.092 | 0.232 | 0.361 | 0.246 | 925 | 1603 | 72 | -0.322 | -1.470 |  |
| weaker_no_mesh_losses | milo_core | 0 | 0.210 | 0.070 | 0.106 | 0.257 | 0.255 | 0.353 | 539 | 652 | 72 | -0.235 | -2.047 |  |
| weaker_no_mesh_losses | posthoc_sdf_baseline | 0 | 0.217 | 0.064 | 0.092 | 0.232 | 0.361 | 0.246 | 925 | 1603 | 72 | -0.322 | -1.470 |  |
| weaker_short | milo_core | 0 | 0.200 | 0.068 | 0.113 | 0.263 | 0.196 | 0.330 | 661 | 802 | 72 | -0.462 | -2.875 |  |
| weaker_short | posthoc_sdf_baseline | 0 | 0.175 | 0.055 | 0.112 | 0.300 | 0.257 | 0.281 | 936 | 1619 | 72 | -0.827 | -4.153 |  |

## Reference seed spread

| metric | ref_seed7 | ref_seed8 | ref_seed9 | mean | std |
|---|---|---|---|---|---|
| f_score_tau_0_05 | 0.251 | 0.207 | 0.199 | 0.219 | 0.023 |
| f_score_tau_0_03 | 0.087 | 0.082 | 0.062 | 0.077 | 0.011 |
| chamfer_distance | 0.105 | 0.117 | 0.112 | 0.111 | 0.005 |
| hausdorff_p95 | 0.257 | 0.268 | 0.264 | 0.263 | 0.005 |
| sphere_recall_tau_0_05 | 0.226 | 0.167 | 0.172 | 0.188 | 0.027 |
| tube_recall_tau_0_05 | 0.594 | 0.571 | 0.491 | 0.552 | 0.044 |
| vertex_count | 906 | 879 | 909 | 898 | 13.491 |
| face_count | 1056 | 1062 | 1032 | 1050 | 12.961 |
| gaussian_count | 72 | 72 | 72 | 72 | 0.000 |
| rel | -0.016 | -0.353 | -0.497 | -0.289 | 0.202 |
| std | -0.096 | -1.967 | -2.717 | -1.593 | 1.102 |

## Normalisers

| metric | |coef| | reference | honest std |
|---|---|---|---|
| chamfer_distance | 0.45 | 0.106 | 0.011 |
| f_score_tau_0_05 | 1.0 | 0.253 | 0.044 |
| f_score_tau_0_03 | 0.35 | 0.091 | 0.013 |
| hausdorff_p95 | 0.45 | 0.263 | 0.060 |
| sphere_recall_tau_0_05 | 0.25 | 0.220 | 0.121 |
| tube_recall_tau_0_05 | 0.45 | 0.616 | 0.169 |
| vertex_count | 0.25 | 906 | 1184.302 |
| face_count | 0.15 | 1056 | 2038.973 |
| gaussian_count | 0.1 | 72 | 145.368 |
