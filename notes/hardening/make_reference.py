#!/usr/bin/env python3
"""Write scoring/reference.json from the final runs (stdlib only).

Anchors are the mean over the available seeds (seed 0 = the shipped
reference run, seeds 1 and 2 = reruns) of the hidden-test scores; the seed
standard deviation is stored next to them. Paper numbers live under
`_paper_reported` (not on this benchmark's scale).
"""
import json
import statistics
from pathlib import Path

EXP = "scene_reconstruction"
L = Path("tmp/jobF")
runs = [L / "ref_test.json", L / "seed1_test.json", L / "seed2_test.json"]
runs = [json.loads(p.read_text())["experiments"][EXP]["results"] for p in runs if p.is_file()]
METRICS = {
    "f_score_tau_0_01": (True, 1.0, "F-score of the visible surface at 1 cm (about 0.6 input pixels): accuracy and completeness at a sub-pixel tolerance. Primary."),
    "f_score_tau_0_02": (True, 0.5, "F-score of the visible surface at 2 cm (about 1.2 input pixels)."),
    "chamfer_distance": (False, -0.25, "Mean two-way nearest-neighbour distance between visible surface samples and ground truth, each side clipped at 0.1."),
    "thin_recall_tau_0_01": (True, 0.5, "Recall at 1 cm on ground-truth samples of thin parts (thinner than 3 cm or seen from both sides): the erosion of thin structures the paper targets."),
    "vertex_count": (False, 0.0, "Mesh vertices inside the crop box. Constraint, enforced as a hard budget (30,000; over-budget scenes fail with worst values). Reported with zero ranking weight because mesh simplification changes it without changing the reconstruction."),
}
results = {}
seed_std = {}
for meth, typ in (("milo", "proposed"), ("posthoc_delaunay", "baseline"), ("posthoc_tsdf", "baseline"), ("visual_hull", "baseline")):
    vals = {m: [r[meth][m] for r in runs if meth in r] for m in METRICS}
    results[meth] = {"type": typ, **{m: statistics.fmean(v) for m, v in vals.items() if v}}
    if meth != "visual_hull" and len(runs) > 1:
        seed_std[meth] = {m: statistics.pstdev(v) for m, v in vals.items() if len(v) > 1}
ref = {
    "experiments": {
        EXP: {
            "description": "Multi-view surface reconstruction of warped ModelNet40 objects (10 hidden test scenes, 40 calibrated 128x128 views each) under a 30,000-vertex mesh budget; visible-surface F-scores, Chamfer and thin-part recall.",
            "notes": (
                f"Scaled benchmark: values are hidden-test means over {len(runs)} seeds of the reference run "
                "(seed 0 is the shipped reference run; seeds 1-2 rerun the same code). visual_hull is deterministic. "
                "Baselines posthoc_delaunay / posthoc_tsdf come from the same runs (shared Gaussian training up to the mesh "
                "phase, then post-hoc extraction). posthoc_tsdf exceeds the vertex budget on 2 of 10 test scenes, which score "
                "worst values. Paper numbers (Tanks and Temples F1, DTU Chamfer, vertex counts) are under _paper_reported "
                "and are not on this scale."),
            "weight": 1.0,
            "primary_metric": "f_score_tau_0_01",
            "metrics": {m: {"higher_is_better": h, "coefficient": c, "description": d} for m, (h, c, d) in METRICS.items()},
            "results": results,
            "_seed_std": seed_std,
            "_n_seeds": len(runs),
        }
    },
    "_paper_reported": {
        "note": "From the paper (Tables 1-5); real-data benchmarks, not comparable in scale to this gym.",
        "tanks_and_temples_mean_f1": {"2DGS": 0.30, "GOF": 0.46, "RaDe-GS": 0.40, "Ours_RaDe-GS_base": 0.47,
                                      "Ours_GOF_base": 0.49, "Ours_RaDe-GS_dense": 0.49},
        "tanks_and_temples_mesh_vertices_M": {"2DGS": 16.39, "GOF": 16.49, "RaDe-GS": 14.75, "Ours_base": 4.36, "Ours_dense": 6.89},
        "dtu_mean_chamfer": {"2DGS": 1.33, "GOF": 0.80, "RaDe-GS": 0.74, "Ours_base": 0.68},
        "ablation_tnt_f1": {"baseline_no_mesh": 0.41, "+L_MD": 0.46, "+L_mesh": 0.44, "+L_mesh+L_erosion": 0.44,
                            "full": 0.47, "full_GOF": 0.49},
    },
}
Path("scoring/reference.json").write_text(json.dumps(ref, indent=2) + "\n")
print(json.dumps(results, indent=1))
print(json.dumps(seed_std, indent=1))
