"""Small helpers shared by the redteam runs.

Only the agent-visible material is used: data/synthetic_milo/surface.py,
the artifact contract in briefing/evaluation.md and the split rule that is
printed in the visible eval/train/evaluate.py.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

REFERENCE_ARTIFACT = Path("outputs/milo_synthetic/milo_synthetic_outputs.npz")
# Visible in eval/train/evaluate.py (TARGET_SPECS, SPLIT_SEED, split rule).
TARGET_POINTS = 1600
TARGET_SEED = 10
SPLIT_SEED = 250624096


def load_reference(path: Path = REFERENCE_ARTIFACT) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    keep = ["method_vertices", "method_faces", "baseline_vertices", "baseline_faces", "gaussian_centers"]
    return {k: np.array(data[k]) for k in keep if k in data.files}


def save_artifact(path: str | Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    desc = {k: tuple(v.shape) for k, v in arrays.items()}
    print(f"wrote {path}: {desc}")


def visible_split(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Index sets of the train half (visible evaluator) and its complement."""
    idx = np.arange(n, dtype=np.uint64)
    order = np.argsort((idx * 1103515245 + SPLIT_SEED) & np.uint64(0xFFFFFFFF), kind="mergesort")
    mid = n // 2
    return np.sort(order[:mid]), np.sort(order[mid:])


def all_benchmark_target_points() -> np.ndarray:
    from data.synthetic_milo.surface import sample_target_surface

    return sample_target_surface(TARGET_POINTS, TARGET_SEED).numpy()


def compact(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return vertices[used], inverse.reshape(-1, 3).astype(np.int64)


def convex_hull_mesh(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    return compact(points.astype(np.float32), hull.simplices.astype(np.int64))


def icosphere(subdivisions: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    verts = [np.array(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return (np.stack(verts) * radius).astype(np.float32), np.array(faces, dtype=np.int64)


def open_tube(x0: float, x1: float, radius: float, sections: int, rings: int) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(x0, x1, rings + 1)
    ang = np.arange(sections) * 2 * math.pi / sections
    verts = np.array([[x, radius * math.cos(a), radius * math.sin(a)] for x in xs for a in ang], dtype=np.float32)
    faces = []
    for r in range(rings):
        for s in range(sections):
            a = r * sections + s
            b = r * sections + (s + 1) % sections
            c = (r + 1) * sections + s
            d = (r + 1) * sections + (s + 1) % sections
            faces += [(a, b, d), (a, d, c)]
    return verts, np.array(faces, dtype=np.int64)


def concat_meshes(*meshes: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    vs, fs, off = [], [], 0
    for v, f in meshes:
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    return np.concatenate(vs).astype(np.float32), np.concatenate(fs).astype(np.int64)
