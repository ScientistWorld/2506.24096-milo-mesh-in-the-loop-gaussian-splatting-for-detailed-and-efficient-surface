#!/usr/bin/env python
"""Minimal official MILo functional smoke test.

This script does not reproduce the paper's quantitative results. It verifies
that the packaged upstream implementation can execute MILo's core mesh path:
rotation-aware Gaussian pivots, Delaunay tetrahedralization, differentiable
marching tetrahedra, and gradients back to Gaussian/SDF variables.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import torch

USING_SCIPY_DELAUNAY_FALLBACK = False


def _add_official_paths() -> Path:
    root = Path(__file__).resolve().parent / "official_milo"
    sys.path.insert(0, str(root / "milo"))
    sys.path.insert(0, str(root / "submodules" / "Depth-Anything-V2"))
    return root


def _install_official_namespace_stubs(root: Path) -> None:
    """Avoid heavy official package initializers for this narrow smoke path."""

    for package_name in ("functional", "scene"):
        if package_name in sys.modules:
            continue
        package_mod = types.ModuleType(package_name)
        package_mod.__path__ = [str(root / "milo" / package_name)]
        sys.modules[package_name] = package_mod


def _install_renderer_import_stubs() -> None:
    """Provide renderer modules imported by official files but unused here."""

    if "simple_knn._C" not in sys.modules:
        simple_mod = types.ModuleType("simple_knn")
        simple_c_mod = types.ModuleType("simple_knn._C")

        def _unused_dist_cuda2(*args, **kwargs):
            raise RuntimeError("simple_knn is not used by the official MILo smoke test")

        simple_c_mod.distCUDA2 = _unused_dist_cuda2
        simple_mod._C = simple_c_mod
        sys.modules["simple_knn"] = simple_mod
        sys.modules["simple_knn._C"] = simple_c_mod

    if "diff_gaussian_rasterization_ms" not in sys.modules:
        diff_mod = types.ModuleType("diff_gaussian_rasterization_ms")

        class _UnusedRasterizationSettings:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("diff_gaussian_rasterization_ms is not used by the official MILo smoke test")

        class _UnusedRasterizer:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("diff_gaussian_rasterization_ms is not used by the official MILo smoke test")

        diff_mod.GaussianRasterizationSettings = _UnusedRasterizationSettings
        diff_mod.GaussianRasterizer = _UnusedRasterizer
        sys.modules["diff_gaussian_rasterization_ms"] = diff_mod

    if "nvdiffrast" not in sys.modules:
        nv_mod = types.ModuleType("nvdiffrast")
        nv_torch_mod = types.ModuleType("nvdiffrast.torch")

        class _UnusedRasterContext:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("nvdiffrast is not used by the official MILo smoke test")

        def _unused_rasterize(*args, **kwargs):
            raise RuntimeError("nvdiffrast is not used by the official MILo smoke test")

        nv_torch_mod.RasterizeGLContext = _UnusedRasterContext
        nv_torch_mod.RasterizeCudaContext = _UnusedRasterContext
        nv_torch_mod.rasterize = _unused_rasterize
        nv_mod.torch = nv_torch_mod
        sys.modules["nvdiffrast"] = nv_mod
        sys.modules["nvdiffrast.torch"] = nv_torch_mod


def _install_triangulation_import_fallback() -> None:
    """Install a SciPy-backed shim for the Tetra-NeRF C++ extension import."""

    global USING_SCIPY_DELAUNAY_FALLBACK
    try:
        import tetranerf.utils.extension.cpp  # noqa: F401
        return
    except Exception:
        pass

    import numpy as np
    from scipy.spatial import Delaunay

    tetranerf_mod = types.ModuleType("tetranerf")
    utils_mod = types.ModuleType("tetranerf.utils")
    extension_mod = types.ModuleType("tetranerf.utils.extension")
    cpp_mod = types.ModuleType("tetranerf.utils.extension.cpp")

    def triangulate(points: torch.Tensor) -> torch.Tensor:
        points_np = points.detach().cpu().numpy()
        simplices = Delaunay(points_np).simplices.astype(np.int64, copy=False)
        return torch.from_numpy(simplices)

    cpp_mod.triangulate = triangulate
    extension_mod.cpp = cpp_mod
    utils_mod.extension = extension_mod
    tetranerf_mod.utils = utils_mod
    sys.modules["tetranerf"] = tetranerf_mod
    sys.modules["tetranerf.utils"] = utils_mod
    sys.modules["tetranerf.utils.extension"] = extension_mod
    sys.modules["tetranerf.utils.extension.cpp"] = cpp_mod
    USING_SCIPY_DELAUNAY_FALLBACK = True


def _make_gaussians(device: torch.device, n_gaussians: int = 24) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device)
    generator.manual_seed(7)

    means = torch.randn((n_gaussians, 3), generator=generator, device=device)
    means = means / means.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    means = means * torch.tensor([0.42, 0.30, 0.34], device=device)
    means = means + 0.025 * torch.randn((n_gaussians, 3), generator=generator, device=device)
    means.requires_grad_(True)

    scales = 0.08 + 0.04 * torch.rand((n_gaussians, 3), generator=generator, device=device)
    rotations = torch.randn((n_gaussians, 4), generator=generator, device=device)
    rotations = rotations / rotations.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return means, scales, rotations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-gaussians", type=int, default=24)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("official MILo smoke test requires CUDA")

    official_root = _add_official_paths()
    _install_official_namespace_stubs(official_root)
    _install_renderer_import_stubs()
    _install_triangulation_import_fallback()
    from functional.delaunay import compute_delaunay_triangulation
    from functional.mesh import extract_mesh
    from functional.pivots import extract_gaussian_pivots

    device = torch.device("cuda")
    means, scales, rotations = _make_gaussians(device, args.n_gaussians)

    pivots, pivots_scale = extract_gaussian_pivots(
        means=means,
        scales=scales,
        rotations=rotations,
        scale_pivots_with_downsample_ratio=False,
    )
    delaunay_tets = compute_delaunay_triangulation(
        means=means,
        scales=scales,
        rotations=rotations,
        scale_pivots_with_downsample_ratio=False,
    )

    n_corners = args.n_gaussians * 8
    corner_sdf = torch.full((n_corners,), 0.16, device=device)
    center_sdf = torch.full((args.n_gaussians,), -0.10, device=device)
    pivots_sdf = torch.cat([corner_sdf, center_sdf]).requires_grad_(True)

    mesh = extract_mesh(
        delaunay_tets=delaunay_tets,
        pivots_sdf=pivots_sdf,
        means=means,
        scales=scales,
        rotations=rotations,
        scale_pivots_with_downsample_ratio=False,
        filter_large_edges=True,
    )
    used_large_edge_filter = True
    if mesh.faces.numel() == 0:
        mesh = extract_mesh(
            delaunay_tets=delaunay_tets,
            pivots_sdf=pivots_sdf,
            means=means,
            scales=scales,
            rotations=rotations,
            scale_pivots_with_downsample_ratio=False,
            filter_large_edges=False,
        )
        used_large_edge_filter = False

    if mesh.verts.numel() == 0 or mesh.faces.numel() == 0:
        raise RuntimeError("official MILo mesh extraction produced an empty mesh")

    loss = (mesh.verts.norm(dim=-1) - 0.36).abs().mean()
    loss.backward()

    summary = {
        "uses_official_milo_functional_pipeline": True,
        "uses_scipy_delaunay_fallback": USING_SCIPY_DELAUNAY_FALLBACK,
        "n_gaussians": args.n_gaussians,
        "n_pivots": int(pivots.shape[0]),
        "n_tetrahedra": int(delaunay_tets.shape[0]),
        "n_vertices": int(mesh.verts.shape[0]),
        "n_faces": int(mesh.faces.shape[0]),
        "used_large_edge_filter": used_large_edge_filter,
        "loss": float(loss.detach().cpu()),
        "mean_grad_norm": float(means.grad.norm().detach().cpu()),
        "sdf_grad_norm": float(pivots_sdf.grad.norm().detach().cpu()),
        "pivots_scale_mean": float(pivots_scale.mean().detach().cpu()),
    }

    if summary["mean_grad_norm"] <= 0.0 or summary["sdf_grad_norm"] <= 0.0:
        raise RuntimeError(f"missing differentiable path: {summary}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
