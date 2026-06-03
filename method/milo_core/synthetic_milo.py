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
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import Delaunay

from data.synthetic_milo.surface import make_gaussians, sample_target_surface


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


def initialize_sdf_raw(n_gaussians: int) -> torch.Tensor:
    """Initialize one trainable SDF value per MILo pivot.

    The center pivot starts inside the surface and the eight box corners start
    outside, matching the paper's requirement that Gaussian pivots straddle the
    extracted surface. Values are optimized directly afterward.
    """
    raw = torch.empty(n_gaussians * 9, dtype=torch.float32)
    raw[: n_gaussians * 8] = 0.35
    raw[n_gaussians * 8 :] = -0.35
    return raw


def camera_axes() -> list[tuple[int, int, int]]:
    return [(0, 1, 2), (0, 2, 1), (1, 2, 0)]


def depth_map(points: torch.Tensor, axes: tuple[int, int, int], resolution: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthographic z-buffer over points for a lightweight consistency loss."""
    if points.shape[0] == 0:
        depth = points.new_full((resolution, resolution), 1e6)
        return depth, torch.zeros_like(depth, dtype=torch.bool)
    x_axis, y_axis, z_axis = axes
    xy = (points[:, [x_axis, y_axis]] + 1.05) / 2.10
    ij = torch.floor(xy * resolution).long()
    valid = (
        (ij[:, 0] >= 0)
        & (ij[:, 0] < resolution)
        & (ij[:, 1] >= 0)
        & (ij[:, 1] < resolution)
    )
    if not bool(valid.any()):
        depth = points.new_full((resolution, resolution), 1e6)
        return depth, torch.zeros_like(depth, dtype=torch.bool)
    flat_idx = ij[valid, 1] * resolution + ij[valid, 0]
    z = points[valid, z_axis]
    depth_flat = points.new_full((resolution * resolution,), 1e6)
    if hasattr(depth_flat, "scatter_reduce_"):
        depth_flat.scatter_reduce_(0, flat_idx, z, reduce="amin", include_self=True)
    else:
        for idx, value in zip(flat_idx.tolist(), z):
            depth_flat[idx] = torch.minimum(depth_flat[idx], value)
    depth = depth_flat.reshape(resolution, resolution)
    return depth, depth < 1e5


def mesh_to_gaussian_depth_loss(
    verts: torch.Tensor, means: torch.Tensor, resolution: int
) -> torch.Tensor:
    losses = []
    for axes in camera_axes():
        mesh_depth, mesh_mask = depth_map(verts, axes, resolution)
        gaussian_depth, gaussian_mask = depth_map(means, axes, resolution)
        mask = mesh_mask & gaussian_mask
        if bool(mask.any()):
            losses.append(torch.log1p((mesh_depth[mask] - gaussian_depth[mask]).abs()).mean())
    if not losses:
        return means.new_tensor(0.0)
    return torch.stack(losses).mean()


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
        sdf0 = torch.tanh(initialize_sdf_raw(args.gaussians))
        base_verts, base_faces = marching_tetrahedra(pivots0, sdf0, tets0)
        base_faces = filter_large_edge_faces(base_verts, base_faces, args.max_edge)
        base_verts, base_faces = compact_mesh(base_verts, base_faces)

    means = torch.nn.Parameter(means0.clone())
    sdf_raw = torch.nn.Parameter(initialize_sdf_raw(args.gaussians))
    opt = torch.optim.Adam(
        [
            {"params": [means], "lr": args.lr},
            {"params": [sdf_raw], "lr": args.sdf_lr},
        ]
    )
    tets = tets0
    history = []
    for step in range(args.steps):
        pivots, _ = extract_pivots(means, scales)
        if step and step % args.retriangulate_every == 0:
            tets = delaunay_tets(pivots)
        sdf = torch.tanh(sdf_raw)
        verts, faces = marching_tetrahedra(pivots, sdf, tets)
        faces = filter_large_edge_faces(verts, faces, args.max_edge)
        verts, faces = compact_mesh(verts, faces)
        if verts.shape[0] == 0:
            loss = torch.relu(-sdf[: args.gaussians * 8]).mean() + torch.relu(sdf[-args.gaussians :]).mean() + 1.0
        else:
            surface_loss = symmetric_chamfer(verts, target_points)
            depth_loss = mesh_to_gaussian_depth_loss(verts, means, args.depth_resolution)
            center_sdf = sdf[-args.gaussians :]
            corner_sdf = sdf[: args.gaussians * 8]
            erosion_loss = torch.relu(center_sdf).mean()
            straddle_loss = torch.relu(-corner_sdf).mean()
            sdf_prior_loss = (sdf_raw**2).mean()
            loss = (
                surface_loss
                + args.depth_weight * depth_loss
                + args.erosion_weight * erosion_loss
                + args.straddle_weight * straddle_loss
                + args.offset_weight * sdf_prior_loss
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(args.steps // 10, 1) == 0 or step == args.steps - 1:
            history.append({"step": step, "loss": float(loss.detach())})

    with torch.no_grad():
        pivots, _ = extract_pivots(means, scales)
        sdf = torch.tanh(sdf_raw)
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
        sdf_values=sdf.detach().cpu().numpy(),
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
        "uses_oracle_sdf_loss": False,
        "history": history,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/milo_synthetic")
    parser.add_argument("--gaussians", type=int, default=72)
    parser.add_argument("--target-points", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--retriangulate-every", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.030)
    parser.add_argument("--sdf-lr", type=float, default=0.025)
    parser.add_argument("--max-edge", type=float, default=0.20)
    parser.add_argument("--depth-weight", type=float, default=0.05)
    parser.add_argument("--erosion-weight", type=float, default=0.08)
    parser.add_argument("--straddle-weight", type=float, default=0.02)
    parser.add_argument("--offset-weight", type=float, default=0.01)
    parser.add_argument("--depth-resolution", type=int, default=48)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
