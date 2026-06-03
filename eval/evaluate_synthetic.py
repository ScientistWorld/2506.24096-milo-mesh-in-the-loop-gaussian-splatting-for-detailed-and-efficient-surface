#!/usr/bin/env python3
"""Evaluate MILo synthetic outputs without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    da = cKDTree(b).query(a, k=1)[0].mean()
    db = cKDTree(a).query(b, k=1)[0].mean()
    return float(0.5 * (da + db))


def f_score(a: np.ndarray, b: np.ndarray, threshold: float) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    dist_ab = cKDTree(b).query(a, k=1)[0]
    dist_ba = cKDTree(a).query(b, k=1)[0]
    precision = float((dist_ab < threshold).mean())
    recall = float((dist_ba < threshold).mean())
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def metrics(vertices: np.ndarray, faces: np.ndarray, target: np.ndarray) -> dict:
    return {
        "chamfer_distance": chamfer(vertices, target),
        "f_score_tau_0_05": f_score(vertices, target, 0.05),
        "vertex_count": int(vertices.shape[0]),
        "face_count": int(faces.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/milo_synthetic/milo_synthetic_outputs.npz")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()

    artifact = Path(args.artifact)
    data = np.load(artifact, allow_pickle=True)
    target = data["target_points"]
    scores = {
        "experiments": {
            "synthetic_surface_reconstruction": {
                "results": {
                    "posthoc_sdf_baseline": metrics(
                        data["baseline_vertices"], data["baseline_faces"], target
                    ),
                    "milo_core": metrics(
                        data["method_vertices"], data["method_faces"], target
                    ),
                }
            }
        }
    }
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
