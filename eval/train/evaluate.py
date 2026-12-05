#!/usr/bin/env python3
"""Train-split evaluator for multi-view surface reconstruction.

Scores every method directory under outputs/meshes/ on the visible training
scenes. A method directory holds one triangle mesh per scene,
``outputs/meshes/<method>/<scene_id>.ply``, reconstructed from the posed views
in ``data/scenes/train/<scene_id>/``. The held-out test split is scored the
same way by a separate evaluator.

Everything on the other side of the comparison is fixed here: the ground-truth
surface samples and thin-part labels (data/scenes/train/<id>/gt_points.ply and
crop.json), the crop region of each
scene, the evaluation camera rig, the distance thresholds, the vertex budget,
the validity rules and the number of samples. Every scored number is
recomputed from the raw mesh file; nothing a method writes besides its meshes
is read.

Measurement. The ground truth is the part of the object surface that the
scanner rig sees. The submitted mesh is measured the same way: it is rendered
with a z-buffer from a fixed rig of evaluation cameras around the scene, and
the visible surface points inside the crop region are the predicted samples.
Surfaces hidden behind other surfaces of the same mesh (duplicate or offset
layers, interior faces) therefore neither help nor hurt; only the surface a
viewer actually sees is scored.

A scene whose mesh is missing, unreadable, non-finite, degenerate, a patch or
triangle soup, or over the vertex budget gets the worst value of every
metric. The reported value of each metric is its mean over all training scenes.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENE_DIR = ROOT / "data/scenes/train"
EXPERIMENT = "scene_reconstruction"
SLICE = "train"

TAU = 0.02  # about 1.2 input-image pixels at the object
TAU_TIGHT = 0.01  # about 0.6 input-image pixels at the object
CHAMFER_CLIP = 0.10
VERTEX_BUDGET = 30_000  # vertices inside the crop region of one scene (hard compactness constraint)
FACE_BUDGET = 3 * VERTEX_BUDGET
MAX_BOUNDARY_EDGE_FRACTION = 0.1  # above this the "mesh" is a patch or triangle soup (real meshes: < 0.02)
COORD_LIMIT = 50.0
TOTAL_FACE_LIMIT = 2_000_000  # whole file, including faces outside the crop region
N_SAMPLES = 200_000
SAMPLE_SEED = 20250630

# Evaluation camera rig (same distribution as the ground-truth scanner rig).
EVAL_VIEWS = 64
EVAL_SIZE = 384
FOV_DEG = 40.0
CAM_DIST = 3.0
LOOK_AT_Z = 0.55
ELEV_RANGE_DEG = (12.0, 60.0)
NEAR = 0.05

METRICS = ("f_score_tau_0_01", "f_score_tau_0_02", "chamfer_distance", "thin_recall_tau_0_01", "vertex_count")
WORST = {
    "f_score_tau_0_01": 0.0,
    "f_score_tau_0_02": 0.0,
    "chamfer_distance": CHAMFER_CLIP,
    "thin_recall_tau_0_01": 0.0,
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


# ---------------------------------------------------------------------------
# Visible-surface sampling
# ---------------------------------------------------------------------------


def eval_cameras() -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic rig: stratified elevations, golden-angle azimuths."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    lo, hi = (math.sin(math.radians(a)) for a in ELEV_RANGE_DEG)
    target = np.array([0.0, 0.0, LOOK_AT_Z])
    cams = []
    for i in range(EVAL_VIEWS):
        elev = math.asin(lo + (hi - lo) * (i + 0.5) / EVAL_VIEWS)
        azim = 0.37 + i * golden
        pos = np.array([CAM_DIST * math.cos(elev) * math.cos(azim), CAM_DIST * math.cos(elev) * math.sin(azim),
                        LOOK_AT_Z + CAM_DIST * math.sin(elev)])
        f = target - pos
        f /= np.linalg.norm(f)
        r = np.cross(f, np.array([0.0, 0.0, 1.0]))
        r /= np.linalg.norm(r)
        d = np.cross(f, r)
        rot = np.stack([r, d, f], 0)
        cams.append((rot, -rot @ pos))
    return cams


@torch.no_grad()
def zbuffer(vc: torch.Tensor, faces: torch.Tensor, size: int, f: float, c: float, max_pairs: int = 4_000_000):
    """Per-pixel depth of the nearest face (inf where empty); pixel centres at +0.5."""
    dev = vc.device
    npix = size * size
    zbuf = torch.full((npix,), float("inf"), device=dev, dtype=torch.float64)
    z = vc[:, 2]
    zs = z.clamp_min(1e-9)
    u = f * vc[:, 0] / zs + c
    v = f * vc[:, 1] / zs + c
    keep = (z[faces] > NEAR).all(1)
    ff = faces[keep]
    if ff.numel() == 0:
        return zbuf
    fu, fv, fz = u[ff], v[ff], z[ff]
    x0 = torch.ceil(fu.min(1).values - 0.5).long().clamp(0, size - 1)
    x1 = torch.floor(fu.max(1).values - 0.5).long().clamp(-1, size - 1)
    y0 = torch.ceil(fv.min(1).values - 0.5).long().clamp(0, size - 1)
    y1 = torch.floor(fv.max(1).values - 0.5).long().clamp(-1, size - 1)
    ok = (x1 >= x0) & (y1 >= y0)
    fu, fv, fz, x0, x1, y0, y1 = fu[ok], fv[ok], fz[ok], x0[ok], x1[ok], y0[ok], y1[ok]
    cw = x1 - x0 + 1
    counts = cw * (y1 - y0 + 1)
    if counts.numel() == 0:
        return zbuf
    cum = torch.cumsum(counts, 0)
    start, nf = 0, counts.numel()
    while start < nf:
        base = int(cum[start - 1]) if start > 0 else 0
        end = int(torch.searchsorted(cum, torch.tensor([base + max_pairs], device=dev), right=True)[0])
        end = max(end, start + 1)
        cnt = counts[start:end]
        total = int(cnt.sum())
        loc = torch.repeat_interleave(torch.arange(start, end, device=dev), cnt)
        first = torch.cumsum(cnt, 0) - cnt
        off = torch.arange(total, device=dev) - torch.repeat_interleave(first, cnt)
        px = x0[loc] + off % cw[loc]
        py = y0[loc] + torch.div(off, cw[loc], rounding_mode="floor")
        pxc, pyc = px.double() + 0.5, py.double() + 0.5
        u0, u1, u2 = fu[loc, 0], fu[loc, 1], fu[loc, 2]
        v0, v1, v2 = fv[loc, 0], fv[loc, 1], fv[loc, 2]
        area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
        safe = torch.where(area.abs() > 1e-12, area, torch.ones_like(area))
        w0 = ((u1 - pxc) * (v2 - pyc) - (u2 - pxc) * (v1 - pyc)) / safe
        w1 = ((u2 - pxc) * (v0 - pyc) - (u0 - pxc) * (v2 - pyc)) / safe
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & (area.abs() > 1e-12)
        if bool(inside.any()):
            ii = torch.nonzero(inside).squeeze(1)
            zz = fz[loc[ii]]
            depth = 1.0 / (torch.stack([w0[ii], w1[ii], w2[ii]], 1) / zz).sum(1)
            pid = py[ii] * size + px[ii]
            zbuf.scatter_reduce_(0, pid, depth, reduce="amin", include_self=True)
        start = end
    return zbuf


def visible_points(verts: np.ndarray, faces: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Surface points of the mesh seen by the evaluation rig, inside the crop box."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = torch.tensor(verts, dtype=torch.float64, device=dev)
    fc = torch.tensor(faces, dtype=torch.long, device=dev)
    f = 0.5 * EVAL_SIZE / math.tan(math.radians(FOV_DEG) / 2.0)
    c = 0.5 * EVAL_SIZE
    jj, ii = np.meshgrid(np.arange(EVAL_SIZE), np.arange(EVAL_SIZE), indexing="xy")
    rays = torch.tensor(np.stack([(jj.reshape(-1) + 0.5 - c) / f, (ii.reshape(-1) + 0.5 - c) / f,
                                  np.ones(EVAL_SIZE * EVAL_SIZE)], 1), dtype=torch.float64, device=dev)
    lo_t = torch.tensor(lo, dtype=torch.float64, device=dev)
    hi_t = torch.tensor(hi, dtype=torch.float64, device=dev)
    out = []
    for rot, t in eval_cameras():
        R = torch.tensor(rot, dtype=torch.float64, device=dev)
        T = torch.tensor(t, dtype=torch.float64, device=dev)
        depth = zbuffer(v @ R.T + T, fc, EVAL_SIZE, f, c)
        hit = torch.isfinite(depth)
        pc = rays[hit] * depth[hit][:, None]
        pw = (pc - T) @ R
        inb = (pw >= lo_t).all(1) & (pw <= hi_t).all(1)
        out.append(pw[inb].cpu().numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 3))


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
    if len(faces) > TOTAL_FACE_LIMIT:
        return fail("too_many_faces", face_count=int(len(faces)))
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
    pts = visible_points(verts, faces, lo, hi)
    n_visible = int(len(pts))
    if n_visible < 100:
        return fail("no_visible_surface_in_crop", visible_samples=n_visible)
    rng = np.random.default_rng(SAMPLE_SEED)
    if len(pts) > N_SAMPLES:
        pts = pts[rng.choice(len(pts), N_SAMPLES, replace=False)]
    d_pred = cKDTree(gt).query(pts, k=1)[0]
    d_gt = cKDTree(pts).query(gt, k=1)[0]

    def fscore(tau: float) -> tuple[float, float, float]:
        p = float((d_pred < tau).mean())
        r = float((d_gt < tau).mean())
        return (2 * p * r / (p + r) if p + r > 0 else 0.0), p, r

    f2, p2, r2_ = fscore(TAU)
    f1, p1, r1_ = fscore(TAU_TIGHT)
    chamfer = 0.5 * (float(np.minimum(d_pred, CHAMFER_CLIP).mean()) + float(np.minimum(d_gt, CHAMFER_CLIP).mean()))
    sel = thin if thin.any() else np.ones_like(thin)
    metrics = {
        "f_score_tau_0_01": f1,
        "f_score_tau_0_02": f2,
        "chamfer_distance": chamfer,
        "thin_recall_tau_0_01": float((d_gt[sel] < TAU_TIGHT).mean()),
        "vertex_count": float(vcount),
    }
    info = {"status": "ok", "precision_tau_0_02": p2, "recall_tau_0_02": r2_, "precision_tau_0_01": p1,
            "recall_tau_0_01": r1_, "thin_recall_tau_0_02": float((d_gt[sel] < TAU).mean()),
            "boundary_edge_fraction": bfrac, "crop_faces": int(len(fc)), "visible_samples": n_visible}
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
