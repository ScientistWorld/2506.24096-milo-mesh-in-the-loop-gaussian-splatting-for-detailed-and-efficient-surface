#!/usr/bin/env python3
"""Select the best synthetic MILo artifact from evaluated candidates."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def composite(metrics: dict, baseline: dict) -> float:
    chamfer_gain = baseline["chamfer_distance"] - metrics["chamfer_distance"]
    f_gap = metrics["f_score_tau_0_05"] - baseline["f_score_tau_0_05"]
    vertex_ratio = metrics["vertex_count"] / max(baseline["vertex_count"], 1)
    face_ratio = metrics["face_count"] / max(baseline["face_count"], 1)
    density_penalty = max(vertex_ratio - 1.25, 0.0) + 0.5 * max(face_ratio - 1.25, 0.0)
    return chamfer_gain + 0.08 * f_gap - 0.02 * density_penalty


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-root", default="outputs/milo_synthetic_candidates")
    parser.add_argument("--output-dir", default="outputs/milo_synthetic")
    parser.add_argument("--summary", default="outputs/milo_synthetic/selection_summary.json")
    parser.add_argument("--experiment", default="synthetic_surface_reconstruction")
    args = parser.parse_args()

    candidate_root = Path(args.candidate_root)
    output_dir = Path(args.output_dir)
    candidates = []
    for score_path in sorted(candidate_root.glob("*/scores.json")):
        scores = json.loads(score_path.read_text())
        results = scores["experiments"][args.experiment]["results"]
        baseline = results["posthoc_sdf_baseline"]
        method = results["milo_core"]
        candidates.append(
            {
                "name": score_path.parent.name,
                "score": composite(method, baseline),
                "baseline": baseline,
                "milo_core": method,
                "artifact": str(score_path.parent / "milo_synthetic_outputs.npz"),
            }
        )
    if not candidates:
        raise SystemExit(f"No candidate scores found under {candidate_root}")
    candidates.sort(key=lambda item: item["score"], reverse=True)
    best = candidates[0]
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best["artifact"], output_dir / "milo_synthetic_outputs.npz")
    summary = {"selected": best["name"], "candidates": candidates}
    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
