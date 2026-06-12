#!/usr/bin/env python3
"""Held-out test-slice evaluator for the synthetic MILo gym.

This code is independent from eval/train/ and reads only method artifacts plus,
optionally, the train score file to mirror the train experiment/method set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from data.synthetic_milo.surface import sample_target_surface

SLICE_NAME = "test"
SPLIT_SEED = 250624096
DEFAULT_RUNS = {
    "synthetic_surface_reconstruction": "outputs/milo_synthetic/milo_synthetic_outputs.npz",
}
METHOD_NAME_ALIASES = {
    "baseline": "posthoc_sdf_baseline",
    "method": "milo_core",
}
TARGET_SPECS = {
    "synthetic_surface_reconstruction": {"points": 1600, "seed": 10},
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


def robust_hausdorff_p95(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    dist_ab = cKDTree(b).query(a, k=1)[0]
    dist_ba = cKDTree(a).query(b, k=1)[0]
    return float(max(np.percentile(dist_ab, 95), np.percentile(dist_ba, 95)))


def target_recall(surface: np.ndarray, target: np.ndarray, threshold: float) -> float:
    if len(surface) == 0 or len(target) == 0:
        return 0.0
    distances = cKDTree(surface).query(target, k=1)[0]
    return float((distances < threshold).mean())


def split_target_points(target: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(target), dtype=np.uint64)
    order = np.argsort((idx * 1103515245 + SPLIT_SEED) & np.uint64(0xFFFFFFFF), kind="mergesort")
    midpoint = len(order) // 2
    selected = np.sort(order[midpoint:])
    return target[selected], labels[selected]


def target_points_for_experiment(experiment: str) -> tuple[np.ndarray, np.ndarray]:
    if experiment not in TARGET_SPECS:
        raise ValueError(f"No test target specification is registered for experiment '{experiment}'")
    spec = TARGET_SPECS[experiment]
    target = sample_target_surface(spec["points"], spec["seed"]).detach().cpu().numpy()
    labels = np.full(spec["points"], "tube", dtype=object)
    labels[: int(spec["points"] * 0.72)] = "sphere"
    return split_target_points(target, labels)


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


def mesh_metrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    target: np.ndarray,
    labels: np.ndarray,
    gaussian_count: int,
) -> dict[str, float | int]:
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


def discover_mesh_outputs(data: np.lib.npyio.NpzFile) -> list[tuple[str, np.ndarray, np.ndarray]]:
    outputs = []
    keys = set(data.files)
    for vertices_key in sorted(k for k in keys if k.endswith("_vertices")):
        prefix = vertices_key[: -len("_vertices")]
        faces_key = f"{prefix}_faces"
        if faces_key not in keys:
            continue
        method_name = METHOD_NAME_ALIASES.get(prefix, prefix)
        outputs.append((method_name, data[vertices_key], data[faces_key]))
    if not outputs:
        raise ValueError("Artifact does not contain any '<name>_vertices'/'<name>_faces' mesh pairs")
    return outputs


def evaluate_artifact(artifact: Path, experiment: str) -> dict:
    data = np.load(artifact, allow_pickle=True)
    target, labels = target_points_for_experiment(experiment)
    gaussian_count = int(data["gaussian_centers"].shape[0]) if "gaussian_centers" in data else 0
    return {
        method_name: mesh_metrics(vertices, faces, target, labels, gaussian_count)
        for method_name, vertices, faces in discover_mesh_outputs(data)
    }


def score_experiments_from_train(train_scores_path: Path) -> dict[str, str]:
    if not train_scores_path.exists():
        return DEFAULT_RUNS
    train_scores = json.loads(train_scores_path.read_text())
    train_experiments = train_scores.get("experiments", train_scores)
    experiments = {}
    for experiment, exp_data in train_experiments.items():
        if experiment.startswith("_"):
            continue
        if isinstance(exp_data, dict) and isinstance(exp_data.get("_artifact"), str):
            experiments[experiment] = exp_data["_artifact"]
        elif experiment in DEFAULT_RUNS:
            experiments[experiment] = DEFAULT_RUNS[experiment]
        else:
            raise ValueError(
                f"No default test artifact is registered for train experiment '{experiment}'. "
                "Pass an explicit artifact and experiment to evaluate this custom run."
            )
    return experiments


def required_methods_by_experiment(train_scores_path: Path) -> dict[str, set[str]]:
    if not train_scores_path.exists():
        return {}
    train_scores = json.loads(train_scores_path.read_text())
    train_experiments = train_scores.get("experiments", train_scores)
    required = {}
    for experiment, exp_data in train_experiments.items():
        if experiment.startswith("_") or not isinstance(exp_data, dict):
            continue
        methods = exp_data.get("results", exp_data)
        if not isinstance(methods, dict):
            continue
        required[experiment] = {name for name in methods if not name.startswith("_")}
    return required


def load_existing_scores(path: Path, merge: bool) -> dict:
    if merge and path.exists():
        return json.loads(path.read_text())
    return {"experiments": {}}


def write_scores(
    scores_path: Path,
    experiments: dict[str, str],
    merge: bool,
    required_methods: dict[str, set[str]],
) -> None:
    scores = load_existing_scores(scores_path, merge)
    scores.setdefault("experiments", {})
    for experiment, artifact_name in experiments.items():
        results = evaluate_artifact(Path(artifact_name), experiment)
        expected = required_methods.get(experiment)
        if expected is not None:
            actual = set(results)
            missing = sorted(expected - actual)
            if missing:
                raise ValueError(
                    f"Test artifact for '{experiment}' is missing train-scored methods: {missing}"
                )
            results = {name: results[name] for name in sorted(expected)}
        scores["experiments"][experiment] = {
            "_slice": SLICE_NAME,
            "_artifact": str(Path(artifact_name)),
            "results": results,
        }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default=None)
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--experiment", default="synthetic_surface_reconstruction")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge this experiment into an existing test scores file instead of replacing it.",
    )
    args = parser.parse_args()

    train_scores = Path(args.train_scores)
    if args.artifact:
        experiments = {args.experiment: args.artifact}
    else:
        experiments = score_experiments_from_train(train_scores)
    write_scores(
        Path(args.scores),
        experiments,
        merge=args.merge,
        required_methods=required_methods_by_experiment(train_scores),
    )


if __name__ == "__main__":
    main()
