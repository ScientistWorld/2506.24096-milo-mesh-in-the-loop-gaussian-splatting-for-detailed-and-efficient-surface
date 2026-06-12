#!/usr/bin/env python3
"""Faithful scaled MILo reproduction on a deterministic synthetic scene.

This keeps the paper's computational structure while reducing scene scale:

* train Gaussian primitives from rendered image observations;
* select near-surface Gaussians by accumulated rendering importance;
* generate nine rotation-aware Delaunay pivots per selected Gaussian;
* optimize one trainable SDF value per pivot;
* extract a mesh inside the optimization loop with marching tetrahedra;
* impose RGB/depth/normal image losses and mesh-vs-Gaussian consistency.

The renderer is a small differentiable orthographic splat/raster substitute for
the paper's CUDA renderers; the optimization procedure and coupling losses are
the MILo method rather than a direct surface-distance surrogate.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from data.synthetic_milo.surface import make_gaussians, sample_target_surface
from method.milo_core.synthetic_milo import (
    CUBE_CORNERS,
    compact_mesh,
    delaunay_tets,
    filter_large_edge_faces,
    initialize_sdf_raw,
    marching_tetrahedra,
)


def normalize_quaternion(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = normalize_quaternion(q)
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)


def extract_rotated_pivots(
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    gaussian_idx: torch.Tensor | None = None,
    scale_factor: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MILo/GOF pivot sampling: center plus eight rotated box corners."""
    if gaussian_idx is not None:
        means = means[gaussian_idx]
        scales = scales[gaussian_idx]
        rotations = rotations[gaussian_idx]
    corners = CUBE_CORNERS.to(means.device) * scale_factor
    rot = quaternion_to_matrix(rotations)
    local = scales[:, None, :] * corners[None]
    corner_pivots = torch.bmm(local, rot.transpose(1, 2)) + means[:, None, :]
    pivots = torch.cat([corner_pivots.reshape(-1, 3), means], dim=0)
    pivot_scale = scales.max(dim=-1, keepdim=True).values * scale_factor
    return pivots, torch.cat([pivot_scale.repeat_interleave(8, dim=0), pivot_scale], dim=0)


def camera_axes() -> list[tuple[int, int, int]]:
    return [(0, 1, 2), (0, 2, 1), (1, 2, 0), (1, 0, 2)]


def target_attributes(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sphere_normal = F.normalize(points, dim=-1)
    tube_axis = torch.stack(
        [torch.zeros_like(points[:, 0]), points[:, 1], points[:, 2]], dim=-1
    )
    tube_normal = F.normalize(tube_axis, dim=-1)
    tube_mask = (points[:, 1:].norm(dim=-1) < 0.16) & (points[:, 0].abs() > 0.45)
    normals = torch.where(tube_mask[:, None], tube_normal, sphere_normal)
    colors = 0.5 + 0.5 * normals
    return colors.clamp(0.0, 1.0), normals


def _grid(resolution: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.linspace(-1.05, 1.05, resolution, device=device)
    yy, xx = torch.meshgrid(values, values, indexing="ij")
    return xx, yy


def soft_render_points(
    points: torch.Tensor,
    colors: torch.Tensor,
    normals: torch.Tensor,
    opacities: torch.Tensor,
    axes: tuple[int, int, int],
    resolution: int,
    sigma: float,
) -> dict[str, torch.Tensor]:
    if points.shape[0] == 0:
        zeros = points.new_zeros((resolution, resolution))
        return {
            "rgb": points.new_zeros((3, resolution, resolution)),
            "depth": zeros,
            "normal": points.new_zeros((3, resolution, resolution)),
            "opacity": zeros,
            "importance": points.new_zeros((0,)),
        }
    x_axis, y_axis, z_axis = axes
    xx, yy = _grid(resolution, points.device)
    xy = points[:, [x_axis, y_axis]]
    z = points[:, z_axis]
    dist2 = (xy[:, 0, None, None] - xx[None]) ** 2 + (xy[:, 1, None, None] - yy[None]) ** 2
    alpha = opacities.reshape(-1, 1, 1).clamp(0.0, 1.0)
    weights = alpha * torch.exp(-dist2 / (2.0 * sigma * sigma))
    density = weights.sum(dim=0)
    opacity = 1.0 - torch.exp(-density)
    denom = density + 1e-6
    depth = (weights * z[:, None, None]).sum(dim=0) / denom
    rgb = (weights[:, None] * colors[:, :, None, None]).sum(dim=0) / denom[None]
    normal = (weights[:, None] * normals[:, :, None, None]).sum(dim=0) / denom[None]
    normal = F.normalize(normal, dim=0, eps=1e-6)
    return {
        "rgb": rgb,
        "depth": depth,
        "normal": normal,
        "opacity": opacity,
        "importance": weights.flatten(1).sum(dim=1).detach(),
    }


def render_stack(
    points: torch.Tensor,
    colors: torch.Tensor,
    normals: torch.Tensor,
    opacities: torch.Tensor,
    resolution: int,
    sigma: float,
) -> dict[str, torch.Tensor]:
    views = [
        soft_render_points(points, colors, normals, opacities, axes, resolution, sigma)
        for axes in camera_axes()
    ]
    return {
        "rgb": torch.stack([v["rgb"] for v in views]),
        "depth": torch.stack([v["depth"] for v in views]),
        "normal": torch.stack([v["normal"] for v in views]),
        "opacity": torch.stack([v["opacity"] for v in views]),
        "importance": torch.stack([v["importance"] for v in views]).sum(dim=0)
        if points.shape[0]
        else points.new_zeros((0,)),
    }


def image_loss(pred: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> torch.Tensor:
    visible = target["opacity"].detach().clamp(0.0, 1.0)
    rgb_l1 = (torch.abs(pred["rgb"] - target["rgb"]) * visible[:, None]).sum() / (
        visible.sum() * 3.0 + 1e-6
    )
    depth_l1 = (torch.abs(pred["depth"] - target["depth"]) * visible).sum() / (visible.sum() + 1e-6)
    normal_loss = ((1.0 - (pred["normal"] * target["normal"]).sum(dim=1)) * visible).sum() / (
        visible.sum() + 1e-6
    )
    opacity_loss = F.mse_loss(pred["opacity"], target["opacity"])
    return rgb_l1 + depth_l1 + 0.25 * normal_loss + opacity_loss


def mesh_normals(verts: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if faces.numel() == 0:
        return verts[:0], verts[:0], verts.new_zeros((0,))
    tri = verts[faces]
    centroids = tri.mean(dim=1)
    normals = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    areas = 0.5 * normals.norm(dim=-1)
    normals = F.normalize(normals, dim=-1, eps=1e-6)
    return centroids, normals, areas


def render_mesh(verts: torch.Tensor, faces: torch.Tensor, resolution: int, sigma: float) -> dict[str, torch.Tensor]:
    centroids, normals, areas = mesh_normals(verts, faces)
    colors = 0.5 + 0.5 * normals
    opacities = (areas / (areas.mean().detach().clamp_min(1e-6)) * 0.45).clamp(0.05, 1.0)
    return render_stack(centroids, colors, normals, opacities, resolution, sigma)


def finite_difference_normals(rendered: dict[str, torch.Tensor]) -> torch.Tensor:
    depth = rendered["depth"]
    dzdx = F.pad(depth[:, :, 2:] - depth[:, :, :-2], (1, 1, 0, 0))
    dzdy = F.pad(depth[:, 2:, :] - depth[:, :-2, :], (0, 0, 1, 1))
    normals = torch.stack([-dzdx, -dzdy, torch.ones_like(depth) * 0.08], dim=1)
    return F.normalize(normals, dim=1, eps=1e-6)


def consistency_loss(mesh: dict[str, torch.Tensor], gaussian: dict[str, torch.Tensor]) -> torch.Tensor:
    mask = torch.maximum(mesh["opacity"].detach(), gaussian["opacity"].detach()).clamp(0.0, 1.0)
    depth = (torch.log1p(torch.abs(mesh["depth"] - gaussian["depth"])) * mask).sum() / (mask.sum() + 1e-6)
    normal = ((1.0 - (mesh["normal"] * finite_difference_normals(gaussian).detach()).sum(dim=1)) * mask).sum() / (
        mask.sum() + 1e-6
    )
    return depth + 0.35 * normal


def filter_faces_by_render_consistency(
    verts: torch.Tensor,
    faces: torch.Tensor,
    gaussian_render: dict[str, torch.Tensor],
    resolution: int,
    depth_tolerance: float,
    opacity_threshold: float,
    min_views: int,
) -> torch.Tensor:
    """Drop mesh faces unsupported by the current Gaussian render.

    This mirrors MILo's mesh-in-the-loop assumption that the extracted surface
    should stay consistent with the optimized Gaussian field. It is deliberately
    independent of target/evaluation points.
    """
    if faces.numel() == 0:
        return faces
    with torch.no_grad():
        centroids = verts[faces].mean(dim=1)
        support = torch.zeros((faces.shape[0],), device=verts.device, dtype=torch.int64)
        scale = (resolution - 1) / 2.10
        for view_idx, axes in enumerate(camera_axes()):
            x_axis, y_axis, z_axis = axes
            px = torch.round((centroids[:, x_axis] + 1.05) * scale).long()
            py = torch.round((centroids[:, y_axis] + 1.05) * scale).long()
            in_bounds = (px >= 0) & (px < resolution) & (py >= 0) & (py < resolution)
            px = px.clamp(0, resolution - 1)
            py = py.clamp(0, resolution - 1)
            opacity = gaussian_render["opacity"][view_idx, py, px].detach()
            depth = gaussian_render["depth"][view_idx, py, px].detach()
            z = centroids[:, z_axis]
            consistent = in_bounds & (opacity > opacity_threshold) & ((z - depth).abs() < depth_tolerance)
            support += consistent.to(torch.int64)
        keep = support >= min_views
        if keep.any():
            return faces[keep]
        return faces


def select_surface_gaussians(importance: torch.Tensor, opacities: torch.Tensor, n: int) -> torch.Tensor:
    score = importance + 0.05 * opacities.detach().flatten()
    n = min(n, score.numel())
    return torch.topk(score, k=n, largest=True).indices.sort().values


def posthoc_mesh(
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    selected: torch.Tensor,
    max_edge: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        pivots, _ = extract_rotated_pivots(means, scales, rotations, selected)
        tets = delaunay_tets(pivots)
        sdf = torch.tanh(initialize_sdf_raw(selected.numel()))
        verts, faces = marching_tetrahedra(pivots, sdf, tets)
        faces = filter_large_edge_faces(verts, faces, max_edge)
        return compact_mesh(verts, faces)


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    target_points = sample_target_surface(args.target_points, args.seed + 3)
    target_colors, target_normals = target_attributes(target_points)
    target_opacity = torch.ones(target_points.shape[0])
    target = render_stack(
        target_points,
        target_colors,
        target_normals,
        target_opacity,
        args.image_resolution,
        args.target_sigma,
    )

    means0, scales0 = make_gaussians(args.gaussians, args.seed)
    gen = torch.Generator().manual_seed(args.seed + 19)
    means = torch.nn.Parameter(means0 + args.init_noise * torch.randn(means0.shape, generator=gen))
    log_scales = torch.nn.Parameter(scales0.log())
    rot_raw = torch.nn.Parameter(torch.randn((args.gaussians, 4), generator=gen) * 0.08)
    color_logits = torch.nn.Parameter(torch.zeros((args.gaussians, 3)))
    opacity_logits = torch.nn.Parameter(torch.zeros((args.gaussians, 1)))

    opt_pre = torch.optim.Adam([means, log_scales, rot_raw, color_logits, opacity_logits], lr=args.pretrain_lr)
    pre_history = []
    for step in range(args.pretrain_steps):
        scales = torch.exp(log_scales).clamp(args.min_scale, args.max_scale)
        rotations = normalize_quaternion(torch.cat([torch.ones((args.gaussians, 1)), rot_raw[:, 1:]], dim=1))
        colors = torch.sigmoid(color_logits)
        opacities = torch.sigmoid(opacity_logits)
        primitive_normals = F.normalize(means, dim=-1)
        gaussian = render_stack(means, colors, primitive_normals, opacities[:, 0], args.image_resolution, args.gaussian_sigma)
        normal_reg = (1.0 - (gaussian["normal"] * finite_difference_normals(gaussian)).sum(dim=1)).mean()
        scale_prior = ((scales - scales0) ** 2).mean()
        loss = image_loss(gaussian, target) + args.normal_weight * normal_reg + args.scale_prior_weight * scale_prior
        opt_pre.zero_grad()
        loss.backward()
        opt_pre.step()
        if step % max(args.pretrain_steps // 5, 1) == 0 or step == args.pretrain_steps - 1:
            pre_history.append({"step": step, "loss": float(loss.detach())})

    with torch.no_grad():
        scales = torch.exp(log_scales).clamp(args.min_scale, args.max_scale)
        rotations = normalize_quaternion(torch.cat([torch.ones((args.gaussians, 1)), rot_raw[:, 1:]], dim=1))
        colors = torch.sigmoid(color_logits)
        opacities = torch.sigmoid(opacity_logits)
        primitive_normals = F.normalize(means, dim=-1)
        gaussian = render_stack(means, colors, primitive_normals, opacities[:, 0], args.image_resolution, args.gaussian_sigma)
        selected = select_surface_gaussians(gaussian["importance"], opacities, args.pivot_gaussians)
        base_verts, base_faces = posthoc_mesh(means, scales, rotations, selected, args.max_edge)

    sdf_raw = torch.nn.Parameter(initialize_sdf_raw(selected.numel()))
    opt = torch.optim.Adam(
        [
            {"params": [means, log_scales, rot_raw], "lr": args.geom_lr},
            {"params": [color_logits, opacity_logits], "lr": args.lr},
            {"params": [sdf_raw], "lr": args.sdf_lr},
        ],
    )
    tets = None
    history = []
    best_score = float("inf")
    best_payload = None
    for step in range(args.steps):
        scales = torch.exp(log_scales).clamp(args.min_scale, args.max_scale)
        rotations = normalize_quaternion(torch.cat([torch.ones((args.gaussians, 1)), rot_raw[:, 1:]], dim=1))
        colors = torch.sigmoid(color_logits)
        opacities = torch.sigmoid(opacity_logits)
        primitive_normals = F.normalize(means, dim=-1)
        gaussian = render_stack(means, colors, primitive_normals, opacities[:, 0], args.image_resolution, args.gaussian_sigma)

        pivots, _ = extract_rotated_pivots(means, scales, rotations, selected)
        if tets is None or (step and step % args.retriangulate_every == 0):
            tets = delaunay_tets(pivots)
        sdf = torch.tanh(sdf_raw)
        verts, faces = marching_tetrahedra(pivots, sdf, tets)
        faces = filter_large_edge_faces(verts, faces, args.max_edge)
        verts, faces = compact_mesh(verts, faces)
        faces = filter_faces_by_render_consistency(
            verts,
            faces,
            gaussian,
            args.image_resolution,
            args.face_depth_tolerance,
            args.face_opacity_threshold,
            args.face_min_views,
        )
        verts, faces = compact_mesh(verts, faces)

        gaussian_loss = image_loss(gaussian, target)
        normal_reg = (1.0 - (gaussian["normal"] * finite_difference_normals(gaussian)).sum(dim=1)).mean()
        center_sdf = sdf[-selected.numel() :]
        corner_sdf = sdf[: selected.numel() * 8]
        erosion_loss = torch.relu(center_sdf).mean()
        outside_loss = torch.relu(-corner_sdf).mean()
        interior_loss = F.binary_cross_entropy_with_logits(-center_sdf, torch.ones_like(center_sdf))
        scale_prior = ((scales - scales0) ** 2).mean()
        sdf_prior = (sdf_raw**2).mean()
        if faces.numel() == 0:
            mesh_image = means.new_tensor(1.0)
            mesh_consistency = means.new_tensor(1.0)
        else:
            mesh_render = render_mesh(verts, faces, args.image_resolution, args.mesh_sigma)
            mesh_image = image_loss(mesh_render, target)
            mesh_consistency = consistency_loss(mesh_render, gaussian)
        selection_score = (
            mesh_image.detach()
            + 0.50 * mesh_consistency.detach()
            + 0.25 * gaussian_loss.detach()
            + args.face_penalty_weight * faces.shape[0] / max(base_faces.shape[0], 1)
        )
        if faces.numel() and float(selection_score) < best_score:
            best_score = float(selection_score)
            best_payload = (
                verts.detach().clone(),
                faces.detach().clone(),
                sdf.detach().clone(),
                int(step),
                float(mesh_image.detach()),
                float(mesh_consistency.detach()),
            )
        loss = (
            args.gaussian_weight * gaussian_loss
            + args.mesh_weight * mesh_image
            + args.consistency_weight * mesh_consistency
            + args.normal_weight * normal_reg
            + args.erosion_weight * erosion_loss
            + args.interior_weight * interior_loss
            + args.straddle_weight * outside_loss
            + args.scale_prior_weight * scale_prior
            + args.sdf_prior_weight * sdf_prior
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(args.steps // 10, 1) == 0 or step == args.steps - 1:
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "gaussian_loss": float(gaussian_loss.detach()),
                    "mesh_image_loss": float(mesh_image.detach()),
                    "consistency_loss": float(mesh_consistency.detach()),
                    "vertices": int(verts.shape[0]),
                    "faces": int(faces.shape[0]),
                }
            )

    with torch.no_grad():
        scales = torch.exp(log_scales).clamp(args.min_scale, args.max_scale)
        rotations = normalize_quaternion(torch.cat([torch.ones((args.gaussians, 1)), rot_raw[:, 1:]], dim=1))
        pivots, _ = extract_rotated_pivots(means, scales, rotations, selected)
        if tets is None:
            tets = delaunay_tets(pivots)
        sdf = torch.tanh(sdf_raw)
        final_verts, final_faces = marching_tetrahedra(pivots, sdf, tets)
        final_faces = filter_large_edge_faces(final_verts, final_faces, args.max_edge)
        final_verts, final_faces = compact_mesh(final_verts, final_faces)
        final_faces = filter_faces_by_render_consistency(
            final_verts,
            final_faces,
            gaussian,
            args.image_resolution,
            args.face_depth_tolerance,
            args.face_opacity_threshold,
            args.face_min_views,
        )
        final_verts, final_faces = compact_mesh(final_verts, final_faces)
        if best_payload is None:
            verts, faces, selected_sdf = final_verts, final_faces, sdf.detach().clone()
            best_step = args.steps - 1
            best_mesh_image_loss = None
            best_consistency_loss = None
        else:
            verts, faces, selected_sdf, best_step, best_mesh_image_loss, best_consistency_loss = best_payload

    np.savez(
        out / "milo_synthetic_outputs.npz",
        method_vertices=verts.detach().cpu().numpy(),
        method_faces=faces.detach().cpu().numpy(),
        baseline_vertices=base_verts.detach().cpu().numpy(),
        baseline_faces=base_faces.detach().cpu().numpy(),
        target_points=target_points.detach().cpu().numpy(),
        gaussian_centers=means.detach().cpu().numpy(),
        selected_gaussian_idx=selected.detach().cpu().numpy(),
        sdf_values=selected_sdf.detach().cpu().numpy(),
        pretrain_history=np.array(pre_history, dtype=object),
        history=np.array(history, dtype=object),
    )
    if verts.shape[0] and faces.shape[0]:
        trimesh.Trimesh(verts.detach().cpu().numpy(), faces.detach().cpu().numpy(), process=False).export(out / "milo_mesh.ply")
    if base_verts.shape[0] and base_faces.shape[0]:
        trimesh.Trimesh(base_verts.detach().cpu().numpy(), base_faces.detach().cpu().numpy(), process=False).export(out / "baseline_mesh.ply")

    summary = {
        "supervision": "synthetic_rgb_depth_normal_images",
        "uses_direct_surface_distance_loss": False,
        "uses_rotation_aware_pivots": True,
        "uses_importance_selected_pivots": True,
        "uses_mesh_gaussian_consistency": True,
        "uses_erosion_and_interior_sdf_losses": True,
        "gaussians": args.gaussians,
        "selected_gaussians": int(selected.numel()),
        "pretrain_steps": args.pretrain_steps,
        "steps": args.steps,
        "method_vertices": int(verts.shape[0]),
        "method_faces": int(faces.shape[0]),
        "final_vertices": int(final_verts.shape[0]),
        "final_faces": int(final_faces.shape[0]),
        "baseline_vertices": int(base_verts.shape[0]),
        "baseline_faces": int(base_faces.shape[0]),
        "selected_mesh_step": int(best_step),
        "selected_mesh_score": None if best_score == float("inf") else best_score,
        "selected_mesh_image_loss": best_mesh_image_loss,
        "selected_mesh_consistency_loss": best_consistency_loss,
        "face_depth_tolerance": args.face_depth_tolerance,
        "face_opacity_threshold": args.face_opacity_threshold,
        "face_min_views": args.face_min_views,
        "pretrain_history": pre_history,
        "history": history,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/milo_synthetic")
    parser.add_argument("--gaussians", type=int, default=96)
    parser.add_argument("--pivot-gaussians", type=int, default=72)
    parser.add_argument("--target-points", type=int, default=1600)
    parser.add_argument("--pretrain-steps", type=int, default=80)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--retriangulate-every", type=int, default=40)
    parser.add_argument("--image-resolution", type=int, default=28)
    parser.add_argument("--init-noise", type=float, default=0.10)
    parser.add_argument("--pretrain-lr", type=float, default=0.018)
    parser.add_argument("--lr", type=float, default=0.012)
    parser.add_argument("--geom-lr", type=float, default=0.0015)
    parser.add_argument("--sdf-lr", type=float, default=0.040)
    parser.add_argument("--min-scale", type=float, default=0.040)
    parser.add_argument("--max-scale", type=float, default=0.13)
    parser.add_argument("--max-edge", type=float, default=0.23)
    parser.add_argument("--target-sigma", type=float, default=0.045)
    parser.add_argument("--gaussian-sigma", type=float, default=0.075)
    parser.add_argument("--mesh-sigma", type=float, default=0.060)
    parser.add_argument("--gaussian-weight", type=float, default=0.70)
    parser.add_argument("--mesh-weight", type=float, default=0.80)
    parser.add_argument("--consistency-weight", type=float, default=0.35)
    parser.add_argument("--normal-weight", type=float, default=0.08)
    parser.add_argument("--erosion-weight", type=float, default=0.08)
    parser.add_argument("--interior-weight", type=float, default=0.04)
    parser.add_argument("--straddle-weight", type=float, default=0.03)
    parser.add_argument("--scale-prior-weight", type=float, default=0.04)
    parser.add_argument("--sdf-prior-weight", type=float, default=0.006)
    parser.add_argument("--face-penalty-weight", type=float, default=0.015)
    parser.add_argument("--face-depth-tolerance", type=float, default=0.16)
    parser.add_argument("--face-opacity-threshold", type=float, default=0.04)
    parser.add_argument("--face-min-views", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
