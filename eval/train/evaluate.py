#!/usr/bin/env python3
"""Train-split evaluator for multi-view surface reconstruction.

Scores every method directory under outputs/meshes/ on the visible training
scenes. A method directory holds one triangle mesh per scene,
``outputs/meshes/<method>/<scene_id>.ply``, reconstructed from the posed views
in ``data/scenes/train/<scene_id>/``. The held-out test split is scored the
same way by a separate evaluator.

Everything on the other side of the comparison is fixed here: the ground-truth
surface samples and thin-part labels (data/scenes/train/<id>/gt_points.ply),
the crop region of each scene (crop.json), the distance thresholds, the vertex budget, the validity rules and the
number of samples drawn on a mesh. Every scored number is recomputed from the
raw mesh file; nothing a method writes besides its meshes is read.

A scene whose mesh is missing, unreadable, non-finite, degenerate, a triangle
soup, or over the vertex budget gets the worst value of every metric. The
reported value of each metric is its mean over all test scenes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENE_DIR = ROOT / "data/scenes/train"
EXPERIMENT = "scene_reconstruction"
SLICE = "train"

TAU = 0.02  # primary F-score threshold (about 1.2 input pixels)
TAU_TIGHT = 0.01
CHAMFER_CLIP = 0.10
VERTEX_BUDGET = 60_000  # vertices inside the crop region of one scene
FACE_BUDGET = 3 * VERTEX_BUDGET
MAX_BOUNDARY_EDGE_FRACTION = 0.1  # above this the "mesh" is a patch or triangle soup (real meshes: < 0.02)
COORD_LIMIT = 50.0
N_SAMPLES = 200_000
SAMPLE_SEED = 20250630

METRICS = ("f_score_tau_0_02", "f_score_tau_0_01", "chamfer_distance", "thin_recall_tau_0_02", "vertex_count")
WORST = {
    "f_score_tau_0_02": 0.0,
    "f_score_tau_0_01": 0.0,
    "chamfer_distance": CHAMFER_CLIP,
    "thin_recall_tau_0_02": 0.0,
    "vertex_count": float(VERTEX_BUDGET),
}


def read_points_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii").splitlines()
    n = next(int(line.split()[2]) for line in header if line.startswith("element vertex"))
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("thin", "u1")])
    arr = np.frombuffer(raw, dtype=dtype, count=n, offset=end)
    pts = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
    return pts, arr["thin"].astype(bool)


def load_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.load(str(path), process=False, force="mesh")
    verts = np.asarray(getattr(mesh, "vertices", np.zeros((0, 3))), dtype=np.float64)
    faces = np.asarray(getattr(mesh, "faces", np.zeros((0, 3))), dtype=np.int64)
    return verts, faces


def boundary_edge_fraction(faces: np.ndarray) -> float:
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return float((counts == 1).sum() / max(len(counts), 1))


def score_mesh(verts: np.ndarray, faces: np.ndarray, gt: np.ndarray, thin: np.ndarray,
               lo: np.ndarray, hi: np.ndarray) -> tuple[dict, dict]:
    def fail(reason: str, **extra) -> tuple[dict, dict]:
        return dict(WORST), {"status": "failed", "reason": reason, **extra}

    if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        return fail("bad_array_shape")
    if len(faces) == 0 or len(verts) == 0:
        return fail("no_faces")
    if not np.isfinite(verts).all() or np.abs(verts).max() > COORD_LIMIT:
        return fail("non_finite_or_out_of_range_vertices")
    if faces.min() < 0 or faces.max() >= len(verts):
        return fail("face_index_out_of_range")
    tri = verts[faces]
    cen = tri.mean(1)
    inbox = np.all(cen >= lo, 1) & np.all(cen <= hi, 1)
    fc = faces[inbox]
    if len(fc) == 0:
        return fail("no_faces_in_crop")
    vcount = int(len(np.unique(fc)))
    if vcount > VERTEX_BUDGET or len(fc) > FACE_BUDGET:
        return fail("over_budget", vertex_count=vcount, face_count=int(len(fc)))
    bfrac = boundary_edge_fraction(fc)
    if bfrac > MAX_BOUNDARY_EDGE_FRACTION:
        return fail("triangle_soup", boundary_edge_fraction=bfrac)
    t = tri[inbox]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    total = float(area.sum())
    if not np.isfinite(total) or total <= 1e-10:
        return fail("zero_area")
    rng = np.random.default_rng(SAMPLE_SEED)
    fi = rng.choice(len(fc), size=N_SAMPLES, p=area / total)
    r1 = np.sqrt(rng.random(N_SAMPLES))
    r2 = rng.random(N_SAMPLES)
    s = t[fi]
    pts = (1 - r1)[:, None] * s[:, 0] + (r1 * (1 - r2))[:, None] * s[:, 1] + (r1 * r2)[:, None] * s[:, 2]
    pts = pts[np.all(pts >= lo, 1) & np.all(pts <= hi, 1)]
    if len(pts) == 0:
        return fail("no_samples_in_crop")
    d_pred = cKDTree(gt).query(pts, k=1)[0]
    d_gt = cKDTree(pts).query(gt, k=1)[0]

    def fscore(tau: float) -> tuple[float, float, float]:
        p = float((d_pred < tau).mean())
        r = float((d_gt < tau).mean())
        return (2 * p * r / (p + r) if p + r > 0 else 0.0), p, r

    f2, p2, r2_ = fscore(TAU)
    f1, p1, r1_ = fscore(TAU_TIGHT)
    chamfer = 0.5 * (float(np.minimum(d_pred, CHAMFER_CLIP).mean()) + float(np.minimum(d_gt, CHAMFER_CLIP).mean()))
    thin_recall = float((d_gt[thin] < TAU).mean()) if thin.any() else float((d_gt < TAU).mean())
    metrics = {
        "f_score_tau_0_02": f2,
        "f_score_tau_0_01": f1,
        "chamfer_distance": chamfer,
        "thin_recall_tau_0_02": thin_recall,
        "vertex_count": float(vcount),
    }
    info = {"status": "ok", "precision_tau_0_02": p2, "recall_tau_0_02": r2_, "precision_tau_0_01": p1,
            "recall_tau_0_01": r1_, "boundary_edge_fraction": bfrac, "crop_faces": int(len(fc))}
    return metrics, info


def score_method(method_dir: Path, scenes: list[dict], gts: dict) -> tuple[dict, dict]:
    per_scene = {}
    for sc in scenes:
        sid = sc["id"]
        path = method_dir / f"{sid}.ply"
        if not path.is_file():
            per_scene[sid] = (dict(WORST), {"status": "failed", "reason": "missing_mesh"})
            continue
        try:
            verts, faces = load_mesh(path)
            gt, thin = gts[sid]
            per_scene[sid] = score_mesh(verts, faces, gt, thin, np.asarray(sc["crop_lo"]), np.asarray(sc["crop_hi"]))
        except Exception as exc:  # unreadable or malformed file
            per_scene[sid] = (dict(WORST), {"status": "failed", "reason": f"unreadable: {type(exc).__name__}"})
    mean = {m: float(np.mean([per_scene[s["id"]][0][m] for s in scenes])) for m in METRICS}
    details = {sid: {**vals, **info} for sid, (vals, info) in per_scene.items()}
    return mean, details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meshes", default=str(ROOT / "outputs/meshes"))
    parser.add_argument("--scores", default=str(ROOT / "scoring/scores_train.json"))
    parser.add_argument("--details", default=None, help="optional per-scene JSON output (analysis only)")
    args = parser.parse_args()

    scores_path = Path(args.scores)
    if scores_path.exists():
        scores_path.unlink()
    scenes = []
    for d in sorted(p for p in SCENE_DIR.iterdir() if (p / "gt_points.ply").is_file()):
        crop = json.loads((d / "crop.json").read_text())
        scenes.append({"id": d.name, "crop_lo": crop["crop_lo"], "crop_hi": crop["crop_hi"]})
    gts = {sc["id"]: read_points_ply(SCENE_DIR / sc["id"] / "gt_points.ply") for sc in scenes}
    root = Path(args.meshes)
    methods = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))) if root.is_dir() else []
    results, details = {}, {}
    for mdir in methods:
        results[mdir.name], details[mdir.name] = score_method(mdir, scenes, gts)
        print(mdir.name, json.dumps(results[mdir.name]), flush=True)
    if not results:
        results["no_submission"] = dict(WORST)
    out = {"experiments": {EXPERIMENT: {"_slice": SLICE, "_n_scenes": len(scenes), "results": results}}}
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(out, indent=2))
    if args.details:
        Path(args.details).parent.mkdir(parents=True, exist_ok=True)
        Path(args.details).write_text(json.dumps(details, indent=1))


if __name__ == "__main__":
    main()
