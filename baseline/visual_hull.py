#!/usr/bin/env python3
"""Simple baseline: silhouette visual hull (space carving), no optimisation.

Every input view shows the scene over a constant background colour, so a pixel
is "foreground" when its colour differs from the background. A voxel is kept
when it projects onto foreground in every view that sees it. The hull is
meshed with marching tetrahedra on a regular grid. It needs no Gaussians, no
photometric fitting and no depth, so it bounds what silhouettes alone give.

Usage: python baseline/visual_hull.py --split train [--voxel 0.02]
Writes outputs/meshes/<name>/<scene_id>.ply for every scene of the split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

TRI_TABLE = torch.tensor(
    [
        [-1, -1, -1, -1, -1, -1], [1, 0, 2, -1, -1, -1], [4, 0, 3, -1, -1, -1], [1, 4, 2, 1, 3, 4],
        [3, 1, 5, -1, -1, -1], [2, 3, 0, 2, 5, 3], [1, 4, 0, 1, 5, 4], [4, 2, 5, -1, -1, -1],
        [4, 5, 2, -1, -1, -1], [4, 1, 0, 4, 5, 1], [3, 2, 0, 3, 5, 2], [1, 3, 5, -1, -1, -1],
        [4, 1, 2, 4, 3, 1], [3, 0, 4, -1, -1, -1], [2, 0, 1, -1, -1, -1], [-1, -1, -1, -1, -1, -1],
    ],
    dtype=torch.long,
)
NUM_TRI = torch.tensor([0, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 0], dtype=torch.long)
BASE_EDGES = torch.tensor([0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3], dtype=torch.long)
V_ID = torch.tensor([1, 2, 4, 8], dtype=torch.long)


def kuhn_tets(nx, ny, nz, device):
    ix, iy, iz = torch.meshgrid(torch.arange(nx - 1, device=device), torch.arange(ny - 1, device=device),
                                torch.arange(nz - 1, device=device), indexing="ij")
    ix, iy, iz = ix.reshape(-1), iy.reshape(-1), iz.reshape(-1)

    def vid(dx, dy, dz):
        return ((ix + dx) * ny + (iy + dy)) * nz + (iz + dz)

    c = [vid(0, 0, 0), vid(1, 0, 0), vid(1, 1, 0), vid(0, 1, 0), vid(0, 0, 1), vid(1, 0, 1), vid(1, 1, 1), vid(0, 1, 1)]
    order = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
    return torch.cat([torch.stack([c[a], c[b], c[d], c[e]], 1) for a, b, d, e in order], 0)


@torch.no_grad()
def marching_tets(points, tets, sdf):
    dev = points.device
    occ = sdf > 0
    occ4 = occ[tets.reshape(-1)].reshape(-1, 4)
    s = occ4.sum(-1)
    valid = (s > 0) & (s < 4)
    tv = tets[valid]
    o4 = occ4[valid]
    edges = torch.sort(tv[:, BASE_EDGES.to(dev)].reshape(-1, 2), dim=1)[0]
    uniq, inv = torch.unique(edges, dim=0, return_inverse=True)
    cross = occ[uniq.reshape(-1)].reshape(-1, 2).sum(-1) == 1
    mapping = torch.full((uniq.shape[0],), -1, dtype=torch.long, device=dev)
    mapping[cross] = torch.arange(int(cross.sum()), device=dev)
    idx = mapping[inv].reshape(-1, 6)
    e = uniq[cross]
    s0, s1 = sdf[e[:, 0]], sdf[e[:, 1]]
    w = s0.abs() / (s0.abs() + s1.abs()).clamp_min(1e-12)
    verts = points[e[:, 0]] * (1 - w)[:, None] + points[e[:, 1]] * w[:, None]
    code = (o4.long() * V_ID.to(dev)[None]).sum(-1)
    nt = NUM_TRI.to(dev)[code]
    table = TRI_TABLE.to(dev)
    faces = torch.cat([
        torch.gather(idx[nt == 1], 1, table[code[nt == 1]][:, :3]).reshape(-1, 3),
        torch.gather(idx[nt == 2], 1, table[code[nt == 2]][:, :6]).reshape(-1, 3),
    ], 0)
    used, inv2 = torch.unique(faces.reshape(-1), return_inverse=True)
    return verts[used], inv2.reshape(-1, 3)


@torch.no_grad()
def visual_hull(scene_dir: Path, voxel: float, thresh: float, device):
    meta = json.loads((scene_dir / "cameras.json").read_text())
    bg = torch.tensor(meta["background_rgb"], dtype=torch.float32, device=device)
    sb = meta["scene_bounds"]
    r = sb["platform_radius"]
    lo = torch.tensor([-r, -r, sb["floor_z"] - 0.06], device=device)
    hi = torch.tensor([r, r, sb["floor_z"] + sb["max_height"] + 0.06], device=device)
    n = torch.ceil((hi - lo) / voxel).long() + 1
    nx, ny, nz = (int(v) for v in n)
    gx = lo[0] + voxel * torch.arange(nx, device=device)
    gy = lo[1] + voxel * torch.arange(ny, device=device)
    gz = lo[2] + voxel * torch.arange(nz, device=device)
    X, Y, Z = torch.meshgrid(gx, gy, gz, indexing="ij")
    pts = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)
    keep = torch.ones(pts.shape[0], dtype=torch.bool, device=device)
    W, H = meta["width"], meta["height"]
    for fr in meta["frames"]:
        img = np.asarray(Image.open(scene_dir / fr["file"]).convert("RGB"), dtype=np.float32) / 255.0
        fg = (torch.tensor(img, device=device) - bg).abs().max(-1).values > thresh  # (H, W)
        w2c = torch.tensor(fr["world_to_camera"], dtype=torch.float32, device=device)
        pc = pts @ w2c[:, :3].T + w2c[:, 3]
        z = pc[:, 2].clamp_min(1e-6)
        u = torch.floor(meta["fx"] * pc[:, 0] / z + meta["cx"]).long()
        v = torch.floor(meta["fy"] * pc[:, 1] / z + meta["cy"]).long()
        inimg = (pc[:, 2] > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        hit = torch.zeros_like(keep)
        hit[inimg] = fg[v[inimg], u[inimg]]
        keep &= hit | ~inimg
    sdf = torch.where(keep, -1.0, 1.0)
    tets = kuhn_tets(nx, ny, nz, device)
    return marching_tets(pts, tets, sdf)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train")
    p.add_argument("--voxel", type=float, default=0.03)
    p.add_argument("--thresh", type=float, default=0.04)
    p.add_argument("--name", default="visual_hull")
    p.add_argument("--out-root", default=str(ROOT / "outputs/meshes"))
    args = p.parse_args()
    import trimesh

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for scene_dir in sorted((ROOT / "data/scenes" / args.split).iterdir()):
        if not (scene_dir / "cameras.json").is_file():
            continue
        v, f = visual_hull(scene_dir, args.voxel, args.thresh, device)
        out = Path(args.out_root) / args.name / f"{scene_dir.name}.ply"
        out.parent.mkdir(parents=True, exist_ok=True)
        trimesh.Trimesh(v.cpu().numpy().astype(np.float64), f.cpu().numpy(), process=False).export(str(out))
        print(scene_dir.name, "vertices", v.shape[0], "faces", f.shape[0], flush=True)


if __name__ == "__main__":
    main()
