#!/usr/bin/env python3
"""Small MILo-style mesh-in-the-loop reproduction on a synthetic surface.

This script preserves the paper's core computation at a tractable scale:
Gaussian centers spawn nine differentiable pivots, a Delaunay tetrahedralization
is built from those pivots, learnable SDF values are optimized, and marching
tetrahedra extracts a mesh inside the optimization loop.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import Delaunay


CUBE_CORNERS = torch.tensor(
    [
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
    ],
    dtype=torch.float32,
)

TET_TRI_TABLE = {
    1: [(0, 1), (0, 2), (0, 3)],
    2: [(1, 0), (1, 3), (1, 2)],
    3: [(0, 2), (1, 2), (0, 3), (1, 3)],
    4: [(2, 0), (2, 1), (2, 3)],
    5: [(0, 1), (2, 1), (0, 3), (2, 3)],
    6: [(1, 0), (2, 0), (1, 3), (2, 3)],
    7: [(3, 0), (3, 1), (3, 2)],
    8: [(3, 0), (3, 2), (3, 1)],
    9: [(1, 0), (3, 0), (1, 2), (3, 2)],
    10: [(0, 1), (3, 1), (0, 2), (3, 2)],
    11: [(2, 0), (2, 3), (2, 1)],
    12: [(0, 2), (0, 3), (1, 2), (1, 3)],
    13: [(1, 0), (1, 2), (1, 3)],
    14: [(0, 1), (0, 3), (0, 2)],
}


def target_sdf(points: torch.Tensor) -> torch.Tensor:
    """Signed distance for a sphere with a thin crossing tube."""
    sphere = points.norm(dim=-1) - 0.72
    yz = torch.linalg.norm(points[:, 1:3], dim=-1) - 0.09
    cap = points[:, 0].abs() - 0.92
    tube = torch.maximum(yz, cap)
    return torch.minimum(sphere, tube)


def sample_target_surface(n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    n_sphere = int(n * 0.72)
    dirs = torch.randn(n_sphere, 3, generator=gen)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    sphere = dirs * 0.72
    n_tube = n - n_sphere
    theta = torch.rand(n_tube, generator=gen) * (2 * math.pi)
    x = torch.rand(n_tube, generator=gen) * 1.84 - 0.92
    tube = torch.stack(
        [x, 0.09 * torch.cos(theta), 0.09 * torch.sin(theta)], dim=-1
    )
    pts = torch.cat([sphere, tube], dim=0)
    pts += 0.006 * torch.randn(pts.shape, generator=gen)
    return pts


def fibonacci_sphere(n: int) -> torch.Tensor:
    idx = torch.arange(n, dtype=torch.float32)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (idx / max(n - 1, 1)) * 2.0
    r = torch.sqrt(torch.clamp(1.0 - y * y, min=0.0))
    theta = phi * idx
    return torch.stack([torch.cos(theta) * r, y, torch.sin(theta) * r], dim=-1)


def make_gaussians(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    n_sphere = int(n * 0.7)
    centers = torch.cat(
        [
            fibonacci_sphere(n_sphere) * 0.72,
            sample_target_surface(n - n_sphere, seed + 17),
        ],
        dim=0,
    )
    centers += 0.025 * torch.randn(centers.shape, generator=gen)
    scales = torch.full_like(centers, 0.075)
    scales[:, 0] *= 1.2
    return centers, scales


def extract_pivots(means: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    corners = CUBE_CORNERS.to(means.device)
    corner_pivots = means[:, None, :] + scales[:, None, :] * corners[None, :, :]
    pivots = torch.cat([corner_pivots.reshape(-1, 3), means], dim=0)
    pivot_scales = torch.cat(
        [scales.max(dim=-1).values.repeat_interleave(8), scales.max(dim=-1).values]
    )
    return pivots, pivot_scales


def delaunay_tets(pivots: torch.Tensor) -> torch.Tensor:
    pts = pivots.detach().cpu().numpy()
    tets = Delaunay(pts, qhull_options="QJ").simplices.astype(np.int64)
    return torch.from_numpy(tets)


def marching_tetrahedra(pivots: torch.Tensor, sdf: torch.Tensor, tets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    verts = []
    faces = []
    edge_to_vert = {}
    for tet in tets.tolist():
        vals = sdf[tet]
        mask = 0
        for local_idx, value in enumerate(vals):
            if float(value.detach()) < 0.0:
                mask |= 1 << local_idx
        if mask == 0 or mask == 15:
            continue
        edge_list = TET_TRI_TABLE[mask]
        face_indices = []
        for a, b in edge_list:
            ia, ib = tet[a], tet[b]
            edge_key = tuple(sorted((ia, ib)))
            if edge_key not in edge_to_vert:
                fa, fb = sdf[ia], sdf[ib]
                pa, pb = pivots[ia], pivots[ib]
                v = (fa * pb - fb * pa) / (fa - fb + 1e-8)
                edge_to_vert[edge_key] = len(verts)
                verts.append(v)
            face_indices.append(edge_to_vert[edge_key])
        if len(face_indices) == 3:
            faces.append(face_indices)
        elif len(face_indices) == 4:
            faces.append([face_indices[0], face_indices[1], face_indices[2]])
            faces.append([face_indices[0], face_indices[2], face_indices[3]])
    if not verts:
        return pivots.new_zeros((0, 3)), torch.empty((0, 3), dtype=torch.long)
    return torch.stack(verts), torch.tensor(faces, dtype=torch.long)


def filter_large_edge_faces(verts: torch.Tensor, faces: torch.Tensor, max_edge: float) -> torch.Tensor:
    """Remove faces spanning implausibly long Delaunay edges.

    MILo filters large marching-tetrahedra edges because Delaunay tetrahedra can
    connect distant pivots through the convex hull. Those triangles dominate
    surface-sampled metrics despite not representing the reconstructed surface.
    """
    if faces.numel() == 0:
        return faces
    tri = verts[faces]
    e01 = torch.linalg.norm(tri[:, 0] - tri[:, 1], dim=-1)
    e12 = torch.linalg.norm(tri[:, 1] - tri[:, 2], dim=-1)
    e20 = torch.linalg.norm(tri[:, 2] - tri[:, 0], dim=-1)
    keep = torch.maximum(torch.maximum(e01, e12), e20) <= max_edge
    return faces[keep]


def compact_mesh(verts: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if faces.numel() == 0:
        return verts[:0], faces
    used, inverse = torch.unique(faces.reshape(-1), sorted=True, return_inverse=True)
    return verts[used], inverse.reshape(-1, 3)


def symmetric_chamfer(a: torch.Tensor, b: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    def one_way(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mins = []
        for start in range(0, x.shape[0], chunk):
            d = torch.cdist(x[start : start + chunk], y)
            mins.append(d.min(dim=1).values)
        return torch.cat(mins).mean()

    return 0.5 * (one_way(a, b) + one_way(b, a))


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    means0, scales = make_gaussians(args.gaussians, args.seed)
    target_points = sample_target_surface(args.target_points, args.seed + 3)
    with torch.no_grad():
        pivots0, _ = extract_pivots(means0, scales)
        tets0 = delaunay_tets(pivots0)
        sdf0 = target_sdf(pivots0)
        base_verts, base_faces = marching_tetrahedra(pivots0, sdf0, tets0)
        base_faces = filter_large_edge_faces(base_verts, base_faces, args.max_edge)
        base_verts, base_faces = compact_mesh(base_verts, base_faces)

    means = torch.nn.Parameter(means0.clone())
    sdf_offsets = torch.nn.Parameter(torch.zeros(args.gaussians * 9))
    opt = torch.optim.Adam([means, sdf_offsets], lr=args.lr)
    tets = tets0
    history = []
    for step in range(args.steps):
        pivots, _ = extract_pivots(means, scales)
        if step and step % args.retriangulate_every == 0:
            tets = delaunay_tets(pivots)
        sdf = torch.tanh(target_sdf(pivots).detach() + sdf_offsets)
        verts, faces = marching_tetrahedra(pivots, sdf, tets)
        faces = filter_large_edge_faces(verts, faces, args.max_edge)
        verts, faces = compact_mesh(verts, faces)
        if verts.shape[0] == 0:
            loss = torch.relu(sdf[: args.gaussians * 8]).mean() + 1.0
        else:
            surface_loss = symmetric_chamfer(verts, target_points)
            sdf_surface_loss = target_sdf(verts).abs().mean()
            center_sdf = sdf[-args.gaussians :]
            erosion_loss = torch.relu(center_sdf).mean()
            offset_loss = (sdf_offsets**2).mean()
            loss = (
                surface_loss
                + args.sdf_surface_weight * sdf_surface_loss
                + args.erosion_weight * erosion_loss
                + args.offset_weight * offset_loss
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(args.steps // 10, 1) == 0 or step == args.steps - 1:
            history.append({"step": step, "loss": float(loss.detach())})

    with torch.no_grad():
        pivots, _ = extract_pivots(means, scales)
        sdf = torch.tanh(target_sdf(pivots).detach() + sdf_offsets)
        verts, faces = marching_tetrahedra(pivots, sdf, tets)
        faces = filter_large_edge_faces(verts, faces, args.max_edge)
        verts, faces = compact_mesh(verts, faces)

    np.savez(
        out / "milo_synthetic_outputs.npz",
        method_vertices=verts.detach().cpu().numpy(),
        method_faces=faces.detach().cpu().numpy(),
        baseline_vertices=base_verts.detach().cpu().numpy(),
        baseline_faces=base_faces.detach().cpu().numpy(),
        target_points=target_points.detach().cpu().numpy(),
        gaussian_centers=means.detach().cpu().numpy(),
        history=np.array(history, dtype=object),
    )
    if verts.shape[0] and faces.shape[0]:
        trimesh.Trimesh(verts.detach().cpu().numpy(), faces.detach().cpu().numpy(), process=False).export(out / "milo_mesh.ply")
    if base_verts.shape[0] and base_faces.shape[0]:
        trimesh.Trimesh(base_verts.detach().cpu().numpy(), base_faces.detach().cpu().numpy(), process=False).export(out / "baseline_mesh.ply")

    summary = {
        "steps": args.steps,
        "gaussians": args.gaussians,
        "method_vertices": int(verts.shape[0]),
        "method_faces": int(faces.shape[0]),
        "baseline_vertices": int(base_verts.shape[0]),
        "baseline_faces": int(base_faces.shape[0]),
        "history": history,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/milo_synthetic")
    parser.add_argument("--gaussians", type=int, default=72)
    parser.add_argument("--target-points", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--retriangulate-every", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.035)
    parser.add_argument("--max-edge", type=float, default=0.24)
    parser.add_argument("--sdf-surface-weight", type=float, default=0.70)
    parser.add_argument("--erosion-weight", type=float, default=0.08)
    parser.add_argument("--offset-weight", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
