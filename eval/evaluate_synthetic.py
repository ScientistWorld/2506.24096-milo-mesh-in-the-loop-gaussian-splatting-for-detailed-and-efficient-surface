#!/usr/bin/env python3
"""Evaluate MILo synthetic outputs without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from data.synthetic_milo.surface import sample_target_surface

TARGET_SPECS = {
    "synthetic_surface_reconstruction": {"points": 1600, "seed": 10},
    "synthetic_surface_reconstruction_shifted": {"points": 1600, "seed": 16},
}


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


def target_recall(surface: np.ndarray, target: np.ndarray, threshold: float) -> float:
    if len(surface) == 0 or len(target) == 0:
        return 0.0
    distances = cKDTree(surface).query(target, k=1)[0]
    return float((distances < threshold).mean())


def robust_hausdorff_p95(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    dist_ab = cKDTree(b).query(a, k=1)[0]
    dist_ba = cKDTree(a).query(b, k=1)[0]
    return float(max(np.percentile(dist_ab, 95), np.percentile(dist_ba, 95)))


def sample_mesh_surface(vertices: np.ndarray, faces: np.ndarray, n: int = 2400) -> np.ndarray:
    if len(vertices) == 0:
        return vertices
    if len(faces) == 0:
        return vertices
    tri = vertices[faces]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    total = areas.sum()
    if total <= 0:
        return vertices
    counts = np.floor(areas / total * n).astype(int)
    remainder = n - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(areas / total * n - counts))
        counts[order[:remainder]] += 1
    samples = []
    golden = 0.6180339887498949
    for face, count in zip(tri, counts):
        if count <= 0:
            continue
        idx = np.arange(count, dtype=np.float64)
        u = (idx + 0.5) / count
        v = (idx * golden) % 1.0
        su = np.sqrt(u)
        b0 = 1.0 - su
        b1 = su * (1.0 - v)
        b2 = su * v
        samples.append(b0[:, None] * face[0] + b1[:, None] * face[1] + b2[:, None] * face[2])
    if not samples:
        return vertices
    return np.concatenate(samples, axis=0)


def component_labels(n: int) -> np.ndarray:
    labels = np.full(n, "tube", dtype=object)
    labels[: int(n * 0.72)] = "sphere"
    return labels


def target_points_for_experiment(
    experiment: str, artifact_data: np.lib.npyio.NpzFile
) -> tuple[np.ndarray, np.ndarray]:
    """Return the fixed benchmark target, regenerating it outside method code.

    Older artifacts include target_points for traceability, but the evaluator
    should not trust method-authored labels. Regenerating the target here keeps
    scripts/evaluate.sh sealed in the same spirit as eval/train and eval/test.
    """
    if experiment in TARGET_SPECS:
        spec = TARGET_SPECS[experiment]
        target = sample_target_surface(spec["points"], spec["seed"]).detach().cpu().numpy()
        return target, component_labels(spec["points"])
    if "target_points" not in artifact_data:
        raise ValueError(
            f"No fixed target specification is registered for experiment '{experiment}', "
            "and the artifact does not contain legacy target_points."
        )
    target = artifact_data["target_points"]
    return target, component_labels(len(target))


def metrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    target: np.ndarray,
    labels: np.ndarray,
    gaussian_count: int,
) -> dict:
    surface = sample_mesh_surface(vertices, faces)
    sphere_target = target[labels == "sphere"]
    tube_target = target[labels == "tube"]
    return {
        "chamfer_distance": chamfer(surface, target),
        "f_score_tau_0_05": f_score(surface, target, 0.05),
        "f_score_tau_0_03": f_score(surface, target, 0.03),
        "hausdorff_p95": robust_hausdorff_p95(surface, target),
        "sphere_recall_tau_0_05": target_recall(surface, sphere_target, 0.05),
        "tube_recall_tau_0_05": target_recall(surface, tube_target, 0.05),
        "vertex_count": int(vertices.shape[0]),
        "face_count": int(faces.shape[0]),
        "gaussian_count": int(gaussian_count),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/milo_synthetic/milo_synthetic_outputs.npz")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--experiment", default="synthetic_surface_reconstruction")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge this experiment into an existing scores file instead of replacing it.",
    )
    args = parser.parse_args()

    artifact = Path(args.artifact)
    data = np.load(artifact, allow_pickle=True)
    target, labels = target_points_for_experiment(args.experiment, data)
    gaussian_count = int(data["gaussian_centers"].shape[0]) if "gaussian_centers" in data else 0
    experiment_scores = {
        "results": {
            "posthoc_sdf_baseline": metrics(
                data["baseline_vertices"], data["baseline_faces"], target, labels, gaussian_count
            ),
            "milo_core": metrics(
                data["method_vertices"], data["method_faces"], target, labels, gaussian_count
            ),
        }
    }
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    if args.merge and scores_path.exists():
        scores = json.loads(scores_path.read_text())
        scores.setdefault("experiments", {})[args.experiment] = experiment_scores
    else:
        scores = {"experiments": {args.experiment: experiment_scores}}
    scores_path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
