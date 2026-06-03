#!/usr/bin/env python3
"""Synthetic surface observations for the scaled MILo benchmark.

This module belongs in data/ so both the paper method and future methods can
use the same deterministic benchmark without importing from method/.
"""

from __future__ import annotations

import math

import torch


def sample_target_surface(n: int, seed: int) -> torch.Tensor:
    """Sample a surface with a smooth component and a thin tubular detail."""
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
    """Create a compact pre-mesh-loop Gaussian set from synthetic observations.

    This represents the state after the paper's initial volumetric optimization
    phase: Gaussian centers lie near the observed surface, and MILo's mesh loop
    must refine the mesh induced by those Gaussians.
    """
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
