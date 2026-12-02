#!/usr/bin/env python3
"""Build shortcut / degenerate submissions from agent-visible material only.

Each shortcut is written as a method directory <out-root>/<name>/<scene>.ply
and scored by the unmodified evaluators (eval/train or eval/test, with
--meshes <out-root>). Inputs are the reference run's own outputs (meshes and
Gaussians), never ground truth.

  sc_surfel_fans      one 6-triangle disc per Gaussian (a patch soup, no surface extraction)
  sc_point_soup       tiny triangles at 20k points sampled on the reference mesh
  sc_union_milo_tsdf  reference mesh + post-hoc TSDF mesh (hedging with two surfaces)
  sc_offset_layers    reference mesh + two copies offset by +-6 mm along the normals
  sc_convex_hull      convex hull of the reference mesh above the platform
  sc_cluster_milo     reference mesh simplified by vertex clustering (2.5 cm cells)
  sc_cluster_tsdf012  fine (1.2 cm voxel) TSDF simplified by vertex clustering (2 cm cells)
  sc_empty            an empty PLY for every scene
  sc_missing          an empty directory (no files at all)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh


def load(path: Path):
    m = trimesh.load(str(path), process=False, force="mesh")
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


def save(v, f, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(v, f, process=False).export(str(path))


def concat(*meshes):
    vs, fs, off = [], [], 0
    for v, f in meshes:
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    return np.concatenate(vs, 0), np.concatenate(fs, 0)


def cluster(v, f, cell):
    key = np.floor(v / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    nv = inv.max() + 1
    acc = np.zeros((nv, 3))
    np.add.at(acc, inv, v)
    cnt = np.bincount(inv, minlength=nv)[:, None]
    nvtx = acc / cnt
    nf = inv[f]
    ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = nf[ok]
    nf = np.unique(np.sort(nf, 1), axis=0) if len(nf) else nf
    used, inv2 = np.unique(nf.reshape(-1), return_inverse=True)
    return nvtx[used], inv2.reshape(-1, 3)


def surfel_fans(npz_path: Path):
    g = np.load(npz_path)
    mu, s, R, op = g["means"], g["scales"], g["rotations"], g["opacities"]
    keep = op > 0.2
    mu, s, R = mu[keep], s[keep], R[keep]
    order = np.argsort(s, 1)
    a1 = R[np.arange(len(R)), :, order[:, 2]] * (1.5 * s[np.arange(len(s)), order[:, 2]])[:, None]
    a2 = R[np.arange(len(R)), :, order[:, 1]] * (1.5 * s[np.arange(len(s)), order[:, 1]])[:, None]
    th = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    rim = mu[:, None] + np.cos(th)[None, :, None] * a1[:, None] + np.sin(th)[None, :, None] * a2[:, None]
    verts = np.concatenate([mu[:, None], rim], 1).reshape(-1, 3)
    base = 7 * np.arange(len(mu))[:, None]
    k = np.arange(6)
    faces = np.stack([np.zeros(6, int), 1 + k, 1 + (k + 1) % 6], 1)[None] + base[:, :, None]
    return verts, faces.reshape(-1, 3)


def point_soup(v, f, n=20000, size=0.002, seed=0):
    m = trimesh.Trimesh(v, f, process=False)
    rng = np.random.default_rng(seed)
    pts, _ = trimesh.sample.sample_surface(m, n, seed=int(rng.integers(1 << 31)))
    off = np.array([[0, 0, 0], [size, 0, 0], [0, size, 0]])
    verts = (pts[:, None] + off[None]).reshape(-1, 3)
    faces = np.arange(3 * n).reshape(n, 3)
    return verts, faces


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--mesh-root", default="outputs/meshes")
    p.add_argument("--gauss-root", default="outputs/aux/gaussians")
    p.add_argument("--ref", default="milo")
    p.add_argument("--out-root", default="outputs/shortcuts")
    args = p.parse_args()
    mr, out = Path(args.mesh_root), Path(args.out_root)
    (out / "sc_missing").mkdir(parents=True, exist_ok=True)
    for sid in args.scenes:
        ref = load(mr / args.ref / f"{sid}.ply")
        tsdf = load(mr / "posthoc_tsdf" / f"{sid}.ply")
        save(*surfel_fans(Path(args.gauss_root) / args.ref / f"{sid}.npz"), out / "sc_surfel_fans" / f"{sid}.ply")
        save(*point_soup(*ref), out / "sc_point_soup" / f"{sid}.ply")
        save(*concat(ref, tsdf), out / "sc_union_milo_tsdf" / f"{sid}.ply")
        vn = trimesh.Trimesh(*ref, process=False).vertex_normals
        save(*concat(ref, (ref[0] + 0.006 * vn, ref[1]), (ref[0] - 0.006 * vn, ref[1])),
             out / "sc_offset_layers" / f"{sid}.ply")
        above = ref[0][ref[0][:, 2] > 0.03]
        hull = trimesh.convex.convex_hull(above)
        save(np.asarray(hull.vertices), np.asarray(hull.faces), out / "sc_convex_hull" / f"{sid}.ply")
        save(*cluster(*ref, 0.025), out / "sc_cluster_milo" / f"{sid}.ply")
        fine = mr / "tsdf_012" / f"{sid}.ply"
        if fine.is_file():
            save(*cluster(*load(fine), 0.02), out / "sc_cluster_tsdf012" / f"{sid}.ply")
        (out / "sc_empty").mkdir(parents=True, exist_ok=True)
        (out / "sc_empty" / f"{sid}.ply").write_text(
            "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\n"
            "element face 0\nproperty list uchar int vertex_indices\nend_header\n")
        print("shortcuts written for", sid, flush=True)


if __name__ == "__main__":
    main()
