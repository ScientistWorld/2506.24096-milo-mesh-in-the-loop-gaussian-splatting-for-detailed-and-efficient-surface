#!/usr/bin/env python3
"""Scene construction and rendering for the multi-view surface reconstruction
benchmark.

A scene is one real CAD object (ModelNet40) standing on a textured circular
platform, lit by three fixed coloured directional lights (Lambertian, so
appearance is view independent), observed by perspective cameras over a dark
constant background. The object is the evaluated geometry; the platform is
part of the scene a method has to explain but is never scored.

This module is self-contained (numpy + torch only). It is used offline by the
scene builders, never by an evaluator at scoring time.
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import torch

TARGET_EXTENT = 1.4  # largest bounding-box side of the object after normalisation
PLATFORM_RADIUS = 1.3
PLATFORM_SEGMENTS = 160
CROP_Z = 0.03  # evaluated region starts this far above the platform
CROP_MARGIN = 0.05
BACKGROUND = (0.06, 0.07, 0.09)
IMAGE_SIZE = 128
FOV_DEG = 40.0
N_VIEWS = 40
ELEV_RANGE_DEG = (12.0, 60.0)
CAM_DIST = 3.0
LOOK_AT_Z = 0.55
SUPERSAMPLE = 2
SCAN_VIEWS = 120
SCAN_SIZE = 384
LIGHTS = (
    ((0.40, 0.30, 0.85), (0.70, 0.62, 0.52)),
    ((-0.70, 0.45, 0.40), (0.22, 0.32, 0.50)),
    ((0.15, -0.85, 0.30), (0.28, 0.40, 0.26)),
)
AMBIENT = 0.16
THIN_THICKNESS = 0.03
N_GT_POINTS = 150_000
WARP_AMP = 0.06  # amplitude of the smooth horizontal warp applied to every object
WARP_TERMS = 6


# ---------------------------------------------------------------------------
# Mesh loading and normalisation
# ---------------------------------------------------------------------------


def parse_off(text: str) -> tuple[np.ndarray, np.ndarray]:
    tokens = text.split()
    head = tokens[0]
    if head == "OFF":
        nv, nf = int(tokens[1]), int(tokens[2])
        pos = 4
    elif head.startswith("OFF"):
        nv, nf = int(head[3:]), int(tokens[1])
        pos = 3
    else:
        raise ValueError("not an OFF file")
    verts = np.asarray(tokens[pos : pos + 3 * nv], dtype=np.float64).reshape(nv, 3)
    pos += 3 * nv
    faces = []
    for _ in range(nf):
        k = int(tokens[pos])
        idx = [int(t) for t in tokens[pos + 1 : pos + 1 + k]]
        pos += 1 + k
        for j in range(1, k - 1):
            faces.append((idx[0], idx[j], idx[j + 1]))
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    return verts, faces


def load_modelnet_mesh(zip_path: str | Path, member: str) -> tuple[np.ndarray, np.ndarray]:
    with zipfile.ZipFile(zip_path) as zf:
        text = zf.read(member).decode("latin1")
    verts, faces = parse_off(text)
    tri = verts[faces]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    faces = faces[area2 > 1e-12 * max(area2.max(), 1e-30)]
    return verts, faces


def normalize_object(verts: np.ndarray, yaw: float, aniso: list[float]) -> np.ndarray:
    v = verts - 0.5 * (verts.min(0) + verts.max(0))
    v = v * np.asarray(aniso, dtype=np.float64)[None]
    c, s = math.cos(yaw), math.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    v = v @ rz.T
    ext = (v.max(0) - v.min(0)).max()
    v = v * (TARGET_EXTENT / ext)
    v[:, :2] -= 0.5 * (v[:, :2].min(0) + v[:, :2].max(0))
    v[:, 2] -= v[:, 2].min()
    return v


def warp_object(verts: np.ndarray, seed: int, amp: float = WARP_AMP) -> np.ndarray:
    """Smooth, injective horizontal warp (sum of low-frequency sinusoids).

    Each scene's object is bent by its own private warp so that its geometry is
    not a rigid copy of any public CAD model. Displacements are horizontal, so
    the object keeps standing on the platform; the Jacobian of the displacement
    stays well below 1, so the warp is a diffeomorphism (no self-intersections).
    """
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(WARP_TERMS, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    freqs = dirs * rng.uniform(1.5, 3.0, size=(WARP_TERMS, 1))
    phases = rng.uniform(0.0, 2.0 * math.pi, size=WARP_TERMS)
    disp = rng.normal(size=(WARP_TERMS, 2))
    disp /= np.linalg.norm(disp, axis=1, keepdims=True)
    a = amp / math.sqrt(WARP_TERMS)
    s = np.sin(verts @ freqs.T + phases[None])  # (N, K)
    out = verts.copy()
    out[:, :2] += a * s @ disp
    out[:, :2] -= 0.5 * (out[:, :2].min(0) + out[:, :2].max(0))
    return out


def make_platform() -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, PLATFORM_SEGMENTS, endpoint=False)
    ring = np.stack([PLATFORM_RADIUS * np.cos(ang), PLATFORM_RADIUS * np.sin(ang), np.zeros_like(ang)], 1)
    verts = np.concatenate([np.zeros((1, 3)), ring], 0)
    i = np.arange(PLATFORM_SEGMENTS)
    faces = np.stack([np.zeros_like(i), 1 + i, 1 + (i + 1) % PLATFORM_SEGMENTS], 1)
    return verts, faces.astype(np.int64)


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------


def look_at_w2c(cam_pos: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV convention: x right, y down, z forward."""
    f = target - cam_pos
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.array([0.0, 0.0, 1.0]))
    r = r / np.linalg.norm(r)
    d = np.cross(f, r)
    rot = np.stack([r, d, f], 0)
    return rot, -rot @ cam_pos


def intrinsics(size: int) -> tuple[float, float, float, float]:
    f = 0.5 * size / math.tan(math.radians(FOV_DEG) / 2.0)
    return f, f, 0.5 * size, 0.5 * size


def camera_rig(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    lo, hi = (math.sin(math.radians(a)) for a in ELEV_RANGE_DEG)
    offset = rng.uniform(0.0, 2.0 * math.pi)
    perm = rng.permutation(n)
    cams = []
    for k in range(n):
        i = perm[k]
        elev = math.asin(lo + (hi - lo) * (i + 0.5) / n)
        azim = offset + i * golden
        dist = CAM_DIST * rng.uniform(0.95, 1.05)
        target = np.array([0.0, 0.0, LOOK_AT_Z]) + rng.normal(0.0, 0.03, 3)
        pos = np.array([
            dist * math.cos(elev) * math.cos(azim),
            dist * math.cos(elev) * math.sin(azim),
            LOOK_AT_Z + dist * math.sin(elev),
        ])
        rot, t = look_at_w2c(pos, target)
        cams.append({"R": rot, "t": t, "center": pos})
    return cams


# ---------------------------------------------------------------------------
# Rasterisation (no gradients)
# ---------------------------------------------------------------------------


@torch.no_grad()
def rasterize(verts_cam: torch.Tensor, faces: torch.Tensor, width: int, height: int,
              fx: float, fy: float, cx: float, cy: float, near: float = 0.05,
              max_pairs: int = 6_000_000) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Z-buffer rasterisation with pixel centres at (j + 0.5, i + 0.5).

    Returns per-pixel face index (-1 if empty), perspective-correct
    barycentrics and depth (inf if empty), flattened over H*W.
    """
    dev = verts_cam.device
    npix = width * height
    zbuf = torch.full((npix,), float("inf"), device=dev)
    best_face = torch.full((npix,), -1, dtype=torch.long, device=dev)
    best_bary = torch.zeros((npix, 3), device=dev)
    if faces.numel() == 0:
        return best_face, best_bary, zbuf
    z = verts_cam[:, 2]
    zs = z.clamp_min(1e-9)
    u = fx * verts_cam[:, 0] / zs + cx
    v = fy * verts_cam[:, 1] / zs + cy
    fz = z[faces]
    keep = (fz > near).all(1)
    fidx = torch.nonzero(keep).squeeze(1)
    if fidx.numel() == 0:
        return best_face, best_bary, zbuf
    ff = faces[fidx]
    fu, fv, fzk = u[ff], v[ff], fz[fidx]
    x0 = torch.ceil(fu.min(1).values - 0.5).long()
    x1 = torch.floor(fu.max(1).values - 0.5).long()
    y0 = torch.ceil(fv.min(1).values - 0.5).long()
    y1 = torch.floor(fv.max(1).values - 0.5).long()
    ok = (x1 >= x0) & (y1 >= y0) & (x1 >= 0) & (y1 >= 0) & (x0 <= width - 1) & (y0 <= height - 1)
    x0, x1 = x0.clamp(0, width - 1), x1.clamp(0, width - 1)
    y0, y1 = y0.clamp(0, height - 1), y1.clamp(0, height - 1)
    sel = torch.nonzero(ok).squeeze(1)
    if sel.numel() == 0:
        return best_face, best_bary, zbuf
    fidx, fu, fv, fzk = fidx[sel], fu[sel], fv[sel], fzk[sel]
    x0, x1, y0, y1 = x0[sel], x1[sel], y0[sel], y1[sel]
    cw = x1 - x0 + 1
    counts = cw * (y1 - y0 + 1)
    cum = torch.cumsum(counts, 0)
    nf = counts.numel()
    start = 0
    while start < nf:
        base = int(cum[start - 1]) if start > 0 else 0
        end = int(torch.searchsorted(cum, torch.tensor([base + max_pairs], device=dev), right=True)[0])
        end = max(end, start + 1)
        c = counts[start:end]
        total = int(c.sum())
        loc = torch.repeat_interleave(torch.arange(start, end, device=dev), c)
        first = torch.cumsum(c, 0) - c
        off = torch.arange(total, device=dev) - torch.repeat_interleave(first, c)
        px = x0[loc] + off % cw[loc]
        py = y0[loc] + torch.div(off, cw[loc], rounding_mode="floor")
        pxc = px.float() + 0.5
        pyc = py.float() + 0.5
        u0, u1, u2 = fu[loc, 0], fu[loc, 1], fu[loc, 2]
        v0, v1, v2 = fv[loc, 0], fv[loc, 1], fv[loc, 2]
        area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
        safe = torch.where(area.abs() > 1e-12, area, torch.ones_like(area))
        w0 = ((u1 - pxc) * (v2 - pyc) - (u2 - pxc) * (v1 - pyc)) / safe
        w1 = ((u2 - pxc) * (v0 - pyc) - (u0 - pxc) * (v2 - pyc)) / safe
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (area.abs() > 1e-12)
        if inside.any():
            ii = torch.nonzero(inside).squeeze(1)
            zz = fzk[loc[ii]]
            b = torch.stack([w0[ii], w1[ii], w2[ii]], 1) / zz
            iz = b.sum(1)
            depth = 1.0 / iz
            bary = b / iz[:, None]
            pid = py[ii] * width + px[ii]
            cmin = torch.full((npix,), float("inf"), device=dev)
            cmin.scatter_reduce_(0, pid, depth, reduce="amin", include_self=True)
            win = depth <= cmin[pid]
            pair = torch.arange(ii.numel(), device=dev)
            wsel = torch.full((npix,), -1, dtype=torch.long, device=dev)
            wsel.scatter_reduce_(0, pid[win], pair[win], reduce="amax", include_self=True)
            upd = (wsel >= 0) & (cmin < zbuf)
            up = torch.nonzero(upd).squeeze(1)
            wp = wsel[up]
            zbuf[up] = depth[wp]
            best_face[up] = fidx[loc[ii[wp]]]
            best_bary[up] = bary[wp]
        start = end
    return best_face, best_bary, zbuf


def to_cam(verts: torch.Tensor, rot: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return verts @ rot.T + t


# ---------------------------------------------------------------------------
# Appearance
# ---------------------------------------------------------------------------


def hsv_to_rgb(h: float, s: float, v: float) -> np.ndarray:
    i = int(h * 6.0) % 6
    f = h * 6.0 - int(h * 6.0)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    return np.array([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i])


def appearance_params(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = hsv_to_rgb(rng.uniform(0, 1), rng.uniform(0.30, 0.55), rng.uniform(0.80, 0.95))
    dirs = rng.normal(size=(4, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    freqs = dirs * rng.uniform(6.0, 14.0, size=(4, 1))
    phases = rng.uniform(0, 2 * math.pi, size=4)
    return {"base": base.tolist(), "freqs": freqs.tolist(), "phases": phases.tolist()}


def albedo(points: torch.Tensor, is_object: torch.Tensor, app: dict) -> torch.Tensor:
    dev = points.device
    freqs = torch.tensor(app["freqs"], dtype=torch.float32, device=dev)
    phases = torch.tensor(app["phases"], dtype=torch.float32, device=dev)
    base = torch.tensor(app["base"], dtype=torch.float32, device=dev)
    noise = 0.5 + 0.5 * torch.sin(points @ freqs.T + phases[None]).mean(1)
    obj = base[None] * (0.72 + 0.28 * noise[:, None])
    checker = (torch.floor(points[:, 0] / 0.2) + torch.floor(points[:, 1] / 0.2)) % 2
    ring = 0.5 + 0.5 * torch.sin(6.0 * points[:, :2].norm(dim=1))
    g = 0.42 + 0.20 * checker + 0.08 * ring
    plat = torch.stack([g, 0.93 * g, 0.85 * g], 1)
    return torch.where(is_object[:, None], obj, plat)


def face_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    tri = verts[faces]
    n = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    return n / n.norm(dim=1, keepdim=True).clamp_min(1e-20)


@torch.no_grad()
def render_rgb(verts: torch.Tensor, faces: torch.Tensor, n_obj_faces: int, app: dict,
               cam: dict, size: int) -> np.ndarray:
    dev = verts.device
    ss = size * SUPERSAMPLE
    fx, fy, cx, cy = intrinsics(ss)
    rot = torch.tensor(cam["R"], dtype=torch.float32, device=dev)
    t = torch.tensor(cam["t"], dtype=torch.float32, device=dev)
    center = torch.tensor(cam["center"], dtype=torch.float32, device=dev)
    fid, bary, _ = rasterize(to_cam(verts, rot, t), faces, ss, ss, fx, fy, cx, cy)
    img = torch.tensor(BACKGROUND, dtype=torch.float32, device=dev)[None].repeat(ss * ss, 1)
    hit = torch.nonzero(fid >= 0).squeeze(1)
    if hit.numel():
        f = fid[hit]
        tri = verts[faces[f]]
        p = (bary[hit][:, :, None] * tri).sum(1)
        n = face_normals(verts, faces)[f]
        flip = ((center[None] - p) * n).sum(1) < 0
        n = torch.where(flip[:, None], -n, n)
        light = torch.full((hit.numel(), 3), AMBIENT, device=dev)
        for ldir, lcol in LIGHTS:
            ld = torch.tensor(ldir, dtype=torch.float32, device=dev)
            ld = ld / ld.norm()
            lc = torch.tensor(lcol, dtype=torch.float32, device=dev)
            light = light + lc[None] * (n @ ld).clamp_min(0.0)[:, None]
        alb = albedo(p, f < n_obj_faces, app)
        img[hit] = (alb * light).clamp(0.0, 1.0)
    img = img.reshape(ss, ss, 3).permute(2, 0, 1)[None]
    img = torch.nn.functional.avg_pool2d(img, SUPERSAMPLE)[0].permute(1, 2, 0)
    return (img.clamp(0, 1) * 255.0 + 0.5).byte().cpu().numpy()


# ---------------------------------------------------------------------------
# Ground truth: visible object surface samples
# ---------------------------------------------------------------------------


def sample_surface(verts: np.ndarray, faces: np.ndarray, n: int, rng: np.random.Generator):
    tri = verts[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    fi = rng.choice(len(faces), size=n, p=area / area.sum())
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    t = tri[fi]
    pts = (1 - r1)[:, None] * t[:, 0] + (r1 * (1 - r2))[:, None] * t[:, 1] + (r1 * r2)[:, None] * t[:, 2]
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-20)
    return pts, nrm


@torch.no_grad()
def scan_visibility(points: np.ndarray, normals: np.ndarray, scene_v: torch.Tensor,
                    scene_f: torch.Tensor, seed: int, eps: float = 0.012) -> tuple[np.ndarray, np.ndarray]:
    dev = scene_v.device
    p = torch.tensor(points, dtype=torch.float32, device=dev)
    nrm = torch.tensor(normals, dtype=torch.float32, device=dev)
    front = torch.zeros(len(points), dtype=torch.bool, device=dev)
    back = torch.zeros(len(points), dtype=torch.bool, device=dev)
    fx, fy, cx, cy = intrinsics(SCAN_SIZE)
    for cam in camera_rig(SCAN_VIEWS, seed):
        rot = torch.tensor(cam["R"], dtype=torch.float32, device=dev)
        t = torch.tensor(cam["t"], dtype=torch.float32, device=dev)
        center = torch.tensor(cam["center"], dtype=torch.float32, device=dev)
        _, _, depth = rasterize(to_cam(scene_v, rot, t), scene_f, SCAN_SIZE, SCAN_SIZE, fx, fy, cx, cy)
        pc = to_cam(p, rot, t)
        z = pc[:, 2].clamp_min(1e-6)
        px = torch.floor(fx * pc[:, 0] / z + cx).long()
        py = torch.floor(fy * pc[:, 1] / z + cy).long()
        inimg = (px >= 0) & (px < SCAN_SIZE) & (py >= 0) & (py < SCAN_SIZE) & (pc[:, 2] > 0.05)
        d = torch.full_like(z, -1.0)
        d[inimg] = depth[py[inimg] * SCAN_SIZE + px[inimg]]
        vis = inimg & (pc[:, 2] <= d + eps)
        side = ((center[None] - p) * nrm).sum(1) > 0
        front |= vis & side
        back |= vis & ~side
    return front.cpu().numpy(), back.cpu().numpy()


def thickness_thin_labels(points: np.ndarray, normals: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Label query points lying on parts thinner than THIN_THICKNESS.

    A sample is thin if another sample with a (anti)parallel normal sits within
    THIN_THICKNESS along its normal and close to its normal line.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    k = 96
    dist, idx = tree.query(points, k=k, distance_upper_bound=THIN_THICKNESS * 1.3)
    valid = np.isfinite(dist)
    idx = np.where(valid, idx, 0)
    d = points[idx] - points[:, None, :]
    along = np.einsum("nkd,nd->nk", d, normals)
    lateral = np.linalg.norm(d - along[..., None] * normals[:, None, :], axis=2)
    par = np.abs(np.einsum("nkd,nd->nk", normals[idx], normals))
    hit = valid & (par > 0.8) & (np.abs(along) > 0.004) & (np.abs(along) < THIN_THICKNESS) & (
        lateral < 0.6 * np.abs(along) + 0.01
    )
    thin = hit.any(1)
    _, nn = tree.query(query, k=1)
    return thin[nn]


def write_points_ply(path: Path, pts: np.ndarray, thin: np.ndarray) -> None:
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("thin", "u1")])
    arr = np.empty(len(pts), dtype=dtype)
    arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr["thin"] = thin.astype(np.uint8)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\nproperty uchar thin\nend_header\n"
    )
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(arr.tobytes())


def build_scene(spec: dict, zip_path: Path, image_dir: Path, device: torch.device,
                preview_path: Path | None = None) -> dict:
    """Render a scene's input views and compute its ground truth.

    Returns a dict with the ground-truth points, thin labels and crop box.
    Writes images and cameras.json into image_dir.
    """
    from PIL import Image

    verts, faces = load_modelnet_mesh(zip_path, spec["source"])
    verts = normalize_object(verts, spec["yaw"], spec["aniso"])
    if spec.get("warp_seed") is not None:
        verts = warp_object(verts, int(spec["warp_seed"]), float(spec.get("warp_amp", WARP_AMP)))
    pv, pf = make_platform()
    scene_v = np.concatenate([verts, pv], 0)
    scene_f = np.concatenate([faces, pf + len(verts)], 0)
    sv = torch.tensor(scene_v, dtype=torch.float32, device=device)
    sf = torch.tensor(scene_f, dtype=torch.long, device=device)
    app = appearance_params(spec["appearance_seed"])

    image_dir.mkdir(parents=True, exist_ok=True)
    (image_dir / "images").mkdir(exist_ok=True)
    cams = camera_rig(N_VIEWS, spec["camera_seed"])
    fx, fy, cx, cy = intrinsics(IMAGE_SIZE)
    frames = []
    previews = []
    for i, cam in enumerate(cams):
        img = render_rgb(sv, sf, len(faces), app, cam, IMAGE_SIZE)
        name = f"images/{i:03d}.png"
        Image.fromarray(img).save(image_dir / name)
        if i < 8:
            previews.append(img)
        w2c = np.concatenate([cam["R"], cam["t"][:, None]], 1)
        frames.append({"file": name, "world_to_camera": w2c.round(8).tolist()})
    meta = {
        "width": IMAGE_SIZE,
        "height": IMAGE_SIZE,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "camera_convention": "opencv (x right, y down, z forward); pixel (i, j) centre at u=j+0.5, v=i+0.5",
        "background_rgb": list(BACKGROUND),
        "scene_bounds": {"center": [0.0, 0.0, 0.7], "radius": 1.6, "floor_z": 0.0,
                         "platform_radius": PLATFORM_RADIUS, "max_height": 1.5},
        "frames": frames,
    }
    (image_dir / "cameras.json").write_text(json.dumps(meta, indent=1))
    if preview_path is not None:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        sheet = np.concatenate([np.concatenate(previews[:4], 1), np.concatenate(previews[4:8], 1)], 0)
        Image.fromarray(sheet).save(preview_path)

    rng = np.random.default_rng(spec["camera_seed"] + 7)
    pts, nrm = sample_surface(verts, faces, 400_000, rng)
    front, back = scan_visibility(pts, nrm, sv, sf, spec["camera_seed"] + 1000)
    visible = front | back
    keep = visible & (pts[:, 2] >= CROP_Z)
    tpts, tnrm = sample_surface(verts, faces, 60_000, rng)
    thick = thickness_thin_labels(tpts, tnrm, pts)
    thin = thick | (front & back)
    gt = pts[keep]
    gthin = thin[keep]
    if len(gt) > N_GT_POINTS:
        sel = rng.choice(len(gt), N_GT_POINTS, replace=False)
        gt, gthin = gt[sel], gthin[sel]
    lo = verts.min(0) - CROP_MARGIN
    hi = verts.max(0) + CROP_MARGIN
    lo[2] = CROP_Z
    return {
        "points": gt,
        "thin": gthin,
        "crop_lo": lo.tolist(),
        "crop_hi": hi.tolist(),
        "n_object_faces": int(len(faces)),
        "visible_fraction": float(visible.mean()),
        "thin_fraction": float(gthin.mean()),
    }
