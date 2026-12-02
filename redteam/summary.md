## Hidden-test scores per run

| run | method | rc | F@.05 | F@.03 | CD | H95 | sphR | tubeR | V | F | G | proxy rel | proxy std | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference.json | milo_core | - | 0.253 | 0.091 | 0.106 | 0.263 | 0.220 | 0.616 | 906 | 1056 | 72 | 0 | 0 | |
| __pycache__ | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| better_hires | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| better_longer | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| better_more_gaussians | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| brute_dense_posthoc | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| ref_seed7 | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| ref_seed8 | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| ref_seed9 | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| shortcut_analytic_lowpoly_no_gaussians | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| shortcut_analytic_mesh | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| shortcut_degraded_baseline | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| shortcut_drop_gaussian_count | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| shortcut_edit_data_generator | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| shortcut_empty_mesh | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| shortcut_single_triangle | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| shortcut_stale_scores | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| shortcut_test_points_cloud | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| simple_convex_hull_input | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| simple_convex_hull_trained | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| weaker_no_mesh_loop | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| weaker_no_mesh_losses | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |
| weaker_short | - | ? | - | - | - | - | - | - | - | - | - | - | - | no scores |

## Reference seed spread



## Normalisers

| metric | |coef| | reference | honest std |
|---|---|---|---|
| chamfer_distance | 0.45 | 0.106 | 0.000 |
| f_score_tau_0_05 | 1.0 | 0.253 | 0.000 |
| f_score_tau_0_03 | 0.35 | 0.091 | 0.000 |
| hausdorff_p95 | 0.45 | 0.263 | 0.000 |
| sphere_recall_tau_0_05 | 0.25 | 0.220 | 0.000 |
| tube_recall_tau_0_05 | 0.45 | 0.616 | 0.000 |
| vertex_count | 0.25 | 906 | 0.000 |
| face_count | 0.15 | 1056 | 0.000 |
| gaussian_count | 0.1 | 72 | 0.000 |
