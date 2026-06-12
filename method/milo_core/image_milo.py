#!/usr/bin/env python3
"""Scaled image-supervised MILo reproduction.

The run keeps MILo's core computation intact at a small synthetic scale:
orthographic image/depth observations supervise a Gaussian primitive set, those
Gaussians spawn nine pivots each, Delaunay tetrahedra define the optimization
domain, trainable pivot SDF values are optimized, and marching tetrahedra is
inside the training loop. The loss compares rendered observations from the
Gaussian representation and the extracted mesh instead of using target point
distances during training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from data.synthetic_milo.surface import make_gaussians, sample_target_surface
from method.milo_core.synthetic_milo import (
    compact_mesh,
    delaunay_tets,
    extract_pivots,
    filter_large_edge_faces,
    initialize_sdf_raw,
    marching_tetrahedra,
)


def camera_axes() -> list[tuple[int, int, int]]:
    return [(0, 1, 2), (0, 2, 1), (1, 2, 0), (1, 0, 2)]


def _grid(resolution: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.linspace(-1.05, 1.05, resolution, device=device)
    yy, xx = torch.meshgrid(values, values, indexing="ij")
    return xx, yy


def soft_render(
    points: torch.Tensor,
    axes: tuple[int, int, int],
    resolution: int,
    sigma: float,
    density_scale: float = 0.55,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable orthographic point splat renderer.

    This is the scaled substitute for the paper's differentiable Gaussian/mesh
    renderers. It produces a soft opacity image and a depth image for either
    Gaussian centers or extracted mesh vertices.
    """
    if points.shape[0] == 0:
        depth = points.new_zeros((resolution, resolution))
        opacity = points.new_zeros((resolution, resolution))
        return depth, opacity
    x_axis, y_axis, z_axis = axes
    xx, yy = _grid(resolution, points.device)
    xy = points[:, [x_axis, y_axis]]
    z = points[:, z_axis]
    dist2 = (xy[:, 0, None, None] - xx[None]) ** 2 + (xy[:, 1, None, None] - yy[None]) ** 2
    weights = torch.exp(-dist2 / (2.0 * sigma * sigma))
    density = weights.sum(dim=0)
    opacity = 1.0 - torch.exp(-density_scale * density)
    depth = (weights * z[:, None, None]).sum(dim=0) / (density + 1e-6)
    return depth, opacity


def render_stack(
    points: torch.Tensor,
    resolution: int,
    sigma: float,
    density_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    depths = []
    opacities = []
    for axes in camera_axes():
        depth, opacity = soft_render(points, axes, resolution, sigma, density_scale)
        depths.append(depth)
        opacities.append(opacity)
    return torch.stack(depths), torch.stack(opacities)


def observation_loss(
    pred_depth: torch.Tensor,
    pred_opacity: torch.Tensor,
    target_depth: torch.Tensor,
    target_opacity: torch.Tensor,
) -> torch.Tensor:
    visible = target_opacity.detach().clamp(0.0, 1.0)
    depth_loss = (torch.abs(pred_depth - target_depth) * visible).sum() / (visible.sum() + 1e-6)
    opacity_loss = F.mse_loss(pred_opacity, target_opacity)
    return depth_loss + opacity_loss


def posthoc_mesh(means: torch.Tensor, scales: torch.Tensor, args: argparse.Namespace) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        pivots, _ = extract_pivots(means, scales)
        tets = delaunay_tets(pivots)
        sdf = torch.tanh(initialize_sdf_raw(means.shape[0]))
        verts, faces = marching_tetrahedra(pivots, sdf, tets)
        faces = filter_large_edge_faces(verts, faces, args.max_edge)
        return compact_mesh(verts, faces)


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    target_points = sample_target_surface(args.target_points, args.seed + 3)
    with torch.no_grad():
        target_depth, target_opacity = render_stack(
            target_points,
            args.image_resolution,
            args.target_sigma,
            args.target_density,
        )

    means0, scales0 = make_gaussians(args.gaussians, args.seed)
    generator = torch.Generator().manual_seed(args.seed + 11)
    means = torch.nn.Parameter(means0 + args.init_noise * torch.randn(means0.shape, generator=generator))
    log_scales = torch.nn.Parameter(scales0.log())

    pre_opt = torch.optim.Adam([means, log_scales], lr=args.pretrain_lr)
    pre_history = []
    for step in range(args.pretrain_steps):
        scales = torch.exp(log_scales).clamp(args.min_scale, args.max_scale)
        depth, opacity = render_stack(means, args.image_resolution, args.gaussian_sigma, args.gaussian_density)
        scale_prior = ((scales - scales0) ** 2).mean()
        loss = observation_loss(depth, opacity, target_depth, target_opacity) + args.scale_prior_weight * scale_prior
        pre_opt.zero_grad()
        loss.backward()
        pre_opt.step()
        if step % max(args.pretrain_steps // 5, 1) == 0 or step == args.pretrain_steps - 1:
            pre_history.append({"step": step, "loss": float(loss.detach())})

    base_means = means.detach().clone()
    base_scales = torch.exp(log_scales.detach()).clamp(args.min_scale, args.max_scale)
    base_verts, base_faces = posthoc_mesh(base_means, base_scales, args)

    sdf_raw = torch.nn.Parameter(initialize_sdf_raw(args.gaussians))
    opt = torch.optim.Adam(
        [
            {"params": [means], "lr": args.lr},
            {"params": [log_scales], "lr": args.scale_lr},
            {"params": [sdf_raw], "lr": args.sdf_lr},
        ]
    )
    tets = None
    history = []
    for step in range(args.steps):
        scales = torch.exp(log_scales).clamp(args.min_scale, args.max_scale)
        pivots, _ = extract_pivots(means, scales)
        if tets is None or (step and step % args.retriangulate_every == 0):
            tets = delaunay_tets(pivots)
        sdf = torch.tanh(sdf_raw)
        verts, faces = marching_tetrahedra(pivots, sdf, tets)
        faces = filter_large_edge_faces(verts, faces, args.max_edge)
        verts, faces = compact_mesh(verts, faces)

        gaussian_depth, gaussian_opacity = render_stack(
            means, args.image_resolution, args.gaussian_sigma, args.gaussian_density
        )
        gaussian_loss = observation_loss(gaussian_depth, gaussian_opacity, target_depth, target_opacity)

        center_sdf = sdf[-args.gaussians :]
        corner_sdf = sdf[: args.gaussians * 8]
        erosion_loss = torch.relu(center_sdf).mean()
        straddle_loss = torch.relu(-corner_sdf).mean()
        scale_prior = ((scales - scales0) ** 2).mean()
        sdf_prior = (sdf_raw**2).mean()
        if verts.shape[0] == 0:
            mesh_loss = means.new_tensor(1.0)
            consistency_loss = means.new_tensor(1.0)
        else:
            mesh_depth, mesh_opacity = render_stack(
                verts, args.image_resolution, args.mesh_sigma, args.mesh_density
            )
            mesh_loss = observation_loss(mesh_depth, mesh_opacity, target_depth, target_opacity)
            mask = torch.maximum(mesh_opacity.detach(), gaussian_opacity.detach()).clamp(0.0, 1.0)
            consistency_loss = (
                torch.abs(mesh_depth - gaussian_depth) * mask
            ).sum() / (mask.sum() + 1e-6) + F.mse_loss(mesh_opacity, gaussian_opacity.detach())

        loss = (
            args.gaussian_weight * gaussian_loss
            + args.mesh_weight * mesh_loss
            + args.consistency_weight * consistency_loss
            + args.erosion_weight * erosion_loss
            + args.straddle_weight * straddle_loss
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
                    "mesh_loss": float(mesh_loss.detach()),
                    "consistency_loss": float(consistency_loss.detach()),
                    "vertices": int(verts.shape[0]),
                    "faces": int(faces.shape[0]),
                }
            )

    with torch.no_grad():
        scales = torch.exp(log_scales).clamp(args.min_scale, args.max_scale)
        pivots, _ = extract_pivots(means, scales)
        if tets is None:
            tets = delaunay_tets(pivots)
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
        pretrain_history=np.array(pre_history, dtype=object),
        history=np.array(history, dtype=object),
    )
    if verts.shape[0] and faces.shape[0]:
        trimesh.Trimesh(verts.detach().cpu().numpy(), faces.detach().cpu().numpy(), process=False).export(out / "milo_mesh.ply")
    if base_verts.shape[0] and base_faces.shape[0]:
        trimesh.Trimesh(base_verts.detach().cpu().numpy(), base_faces.detach().cpu().numpy(), process=False).export(out / "baseline_mesh.ply")

    summary = {
        "supervision": "synthetic_orthographic_depth_opacity",
        "pretrain_steps": args.pretrain_steps,
        "steps": args.steps,
        "gaussians": args.gaussians,
        "method_vertices": int(verts.shape[0]),
        "method_faces": int(faces.shape[0]),
        "baseline_vertices": int(base_verts.shape[0]),
        "baseline_faces": int(base_faces.shape[0]),
        "uses_oracle_sdf_loss": False,
        "uses_target_points_in_training_loss": False,
        "pretrain_history": pre_history,
        "history": history,
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/milo_synthetic")
    parser.add_argument("--gaussians", type=int, default=84)
    parser.add_argument("--target-points", type=int, default=1600)
    parser.add_argument("--pretrain-steps", type=int, default=80)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--retriangulate-every", type=int, default=40)
    parser.add_argument("--image-resolution", type=int, default=32)
    parser.add_argument("--init-noise", type=float, default=0.12)
    parser.add_argument("--pretrain-lr", type=float, default=0.020)
    parser.add_argument("--lr", type=float, default=0.018)
    parser.add_argument("--scale-lr", type=float, default=0.004)
    parser.add_argument("--sdf-lr", type=float, default=0.035)
    parser.add_argument("--min-scale", type=float, default=0.045)
    parser.add_argument("--max-scale", type=float, default=0.14)
    parser.add_argument("--max-edge", type=float, default=0.22)
    parser.add_argument("--target-sigma", type=float, default=0.040)
    parser.add_argument("--target-density", type=float, default=0.24)
    parser.add_argument("--gaussian-sigma", type=float, default=0.075)
    parser.add_argument("--gaussian-density", type=float, default=0.55)
    parser.add_argument("--mesh-sigma", type=float, default=0.060)
    parser.add_argument("--mesh-density", type=float, default=0.70)
    parser.add_argument("--gaussian-weight", type=float, default=0.35)
    parser.add_argument("--mesh-weight", type=float, default=1.0)
    parser.add_argument("--consistency-weight", type=float, default=0.25)
    parser.add_argument("--erosion-weight", type=float, default=0.08)
    parser.add_argument("--straddle-weight", type=float, default=0.04)
    parser.add_argument("--scale-prior-weight", type=float, default=0.05)
    parser.add_argument("--sdf-prior-weight", type=float, default=0.008)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
