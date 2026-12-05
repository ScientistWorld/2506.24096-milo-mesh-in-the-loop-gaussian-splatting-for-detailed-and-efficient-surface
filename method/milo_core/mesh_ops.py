"""Mesh operations for mesh-in-the-loop Gaussian splatting.

* Gaussian pivots (centre + 8 rotated box corners at 3 sigma, official MILo).
* Delaunay tetrahedralisation of the pivots (scipy/Qhull; CGAL in the paper).
* Differentiable marching tetrahedra (port of the Kaolin/DMTet routine used
  by the official MILo code) with the large-edge filter.
* Z-buffer mesh rasterisation; depth and normals are re-evaluated with
  autograd on the winning faces (rasterise-then-interpolate, as nvdiffrast).
* Depth-fusion SDF at arbitrary points (used to (re)initialise pivot SDFs),
  mesh occupancy labels for the interior loss, and a regular-grid TSDF
  extraction used by the post-hoc baseline.
"""

from __future__ import annotations

import numpy as np
import torch

from method.milo_core.gaussians import NEAR, Camera

CUBE = torch.tensor(
    [[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1], [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]],
    dtype=torch.float32,
)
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


# ---------------------------------------------------------------------------
# Pivots, triangulation, SDF parameterisation
# ---------------------------------------------------------------------------


def extract_pivots(means, scales, rots, downsample_ratio: float = 1.0):
    """9 pivots per Gaussian: 8 corners (Gaussian-major) followed by all centres."""
    s = scales * 3.0 / (downsample_ratio ** (1.0 / 3.0))
    corners = CUBE.to(means.device)[None] * s[:, None, :]  # (K, 8, 3)
    piv = torch.einsum("kij,kcj->kci", rots, corners) + means[:, None, :]
    pivots = torch.cat([piv.reshape(-1, 3), means], 0)
    ps = s.max(-1).values
    pscale = torch.cat([ps[:, None].expand(-1, 8).reshape(-1), ps], 0)
    return pivots, pscale


def flatten_pivot_values(v: torch.Tensor) -> torch.Tensor:
    """(K, 9) -> (9K,) matching extract_pivots ordering (column 8 = centre)."""
    return torch.cat([v[:, :8].reshape(-1), v[:, 8]], 0)


def unflatten_pivot_values(v: torch.Tensor, k: int) -> torch.Tensor:
    return torch.cat([v[: 8 * k].reshape(k, 8), v[8 * k :, None]], 1)


def sdf_to_occupancy(sdf: torch.Tensor) -> torch.Tensor:
    return -sdf * 0.99 / 2.0 + 0.5


def occupancy_to_sdf(occ: torch.Tensor) -> torch.Tensor:
    return -(occ - 0.5) * 2.0 / 0.99


def delaunay(points: torch.Tensor) -> torch.Tensor:
    from scipy.spatial import Delaunay

    pts = points.detach().double().cpu().numpy()
    try:
        tri = Delaunay(pts)
    except Exception:
        tri = Delaunay(pts, qhull_options="QJ")
    return torch.from_numpy(tri.simplices.astype(np.int64)).to(points.device)


def marching_tets(vertices, tets, sdf, scales):
    """Marching tetrahedra; sdf > 0 is outside. Returns verts, faces, end points, end scales."""
    dev = vertices.device
    with torch.no_grad():
        occ_n = sdf > 0
        occ_fx4 = occ_n[tets.reshape(-1)].reshape(-1, 4)
        occ_sum = occ_fx4.sum(-1)
        valid = (occ_sum > 0) & (occ_sum < 4)
        if not bool(valid.any()):
            empty = torch.zeros((0, 3), device=dev)
            return empty, torch.zeros((0, 3), dtype=torch.long, device=dev), torch.zeros((0, 2, 3), device=dev), torch.zeros((0, 2), device=dev)
        all_edges = tets[valid][:, BASE_EDGES.to(dev)].reshape(-1, 2)
        all_edges, _ = torch.sort(all_edges, dim=1)
        unique_edges, idx_map = torch.unique(all_edges, dim=0, return_inverse=True)
        mask_edges = occ_n[unique_edges.reshape(-1)].reshape(-1, 2).sum(-1) == 1
        mapping = torch.full((unique_edges.shape[0],), -1, dtype=torch.long, device=dev)
        mapping[mask_edges] = torch.arange(int(mask_edges.sum()), device=dev)
        idx_map = mapping[idx_map].reshape(-1, 6)
        interp_v = unique_edges[mask_edges]
        tetindex = (occ_fx4[valid].long() * V_ID.to(dev)[None]).sum(-1)
        num_tri = NUM_TRI.to(dev)[tetindex]
        table = TRI_TABLE.to(dev)
        faces = torch.cat(
            (
                torch.gather(idx_map[num_tri == 1], 1, table[tetindex[num_tri == 1]][:, :3]).reshape(-1, 3),
                torch.gather(idx_map[num_tri == 2], 1, table[tetindex[num_tri == 2]][:, :6]).reshape(-1, 3),
            ),
            0,
        )
    end_points = vertices[interp_v.reshape(-1)].reshape(-1, 2, 3)
    end_sdf = sdf[interp_v.reshape(-1)].reshape(-1, 2)
    end_scales = scales[interp_v.reshape(-1)].reshape(-1, 2)
    w = end_sdf.abs() / end_sdf.abs().sum(1, keepdim=True).clamp_min(1e-12)
    verts = end_points[:, 0] * w[:, 1:2] + end_points[:, 1] * w[:, 0:1]
    return verts, faces, end_points, end_scales


def filter_large_edges(faces, end_points, end_scales, max_scale: float | None = None):
    """Drop faces whose vertices lie on Delaunay edges longer than the summed pivot scales.

    max_scale caps the per-pivot scale used by the test. With few Gaussians
    some grow very large (they fill the holes left by importance pruning), and
    the uncapped GOF/MILo rule would then accept edges spanning a large part of
    the scene, producing large spurious shards wherever an SDF sign changes.
    """
    if faces.numel() == 0:
        return faces
    dist = (end_points[:, 0] - end_points[:, 1]).norm(dim=-1)
    sc = end_scales if max_scale is None else end_scales.clamp(max=max_scale)
    ok = dist <= sc.sum(1)
    return faces[ok[faces].all(1)]


def compact(verts, faces):
    if faces.numel() == 0:
        return verts[:0], faces
    used, inv = torch.unique(faces.reshape(-1), return_inverse=True)
    return verts[used], inv.reshape(-1, 3)


# ---------------------------------------------------------------------------
# Rasterisation
# ---------------------------------------------------------------------------


@torch.no_grad()
def raster_ids(verts_cam, faces, cam: Camera, max_pairs: int = 6_000_000):
    """Z-buffer: per-pixel winning face index (-1 if empty) and depth (inf if empty)."""
    W, H = cam.width, cam.height
    dev = verts_cam.device
    npix = W * H
    zbuf = torch.full((npix,), float("inf"), device=dev)
    best = torch.full((npix,), -1, dtype=torch.long, device=dev)
    if faces.numel() == 0:
        return best, zbuf
    z = verts_cam[:, 2]
    zs = z.clamp_min(1e-9)
    u = cam.fx * verts_cam[:, 0] / zs + cam.cx
    v = cam.fy * verts_cam[:, 1] / zs + cam.cy
    fz = z[faces]
    fidx = torch.nonzero((fz > NEAR).all(1)).squeeze(1)
    if fidx.numel() == 0:
        return best, zbuf
    ff = faces[fidx]
    fu, fv, fzk = u[ff], v[ff], fz[fidx]
    x0 = torch.ceil(fu.min(1).values - 0.5).long()
    x1 = torch.floor(fu.max(1).values - 0.5).long()
    y0 = torch.ceil(fv.min(1).values - 0.5).long()
    y1 = torch.floor(fv.max(1).values - 0.5).long()
    ok = (x1 >= x0) & (y1 >= y0) & (x1 >= 0) & (y1 >= 0) & (x0 <= W - 1) & (y0 <= H - 1)
    sel = torch.nonzero(ok).squeeze(1)
    if sel.numel() == 0:
        return best, zbuf
    fidx, fu, fv, fzk = fidx[sel], fu[sel], fv[sel], fzk[sel]
    x0, x1 = x0[sel].clamp(0, W - 1), x1[sel].clamp(0, W - 1)
    y0, y1 = y0[sel].clamp(0, H - 1), y1[sel].clamp(0, H - 1)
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
        pxc, pyc = px.float() + 0.5, py.float() + 0.5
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
            iz = (torch.stack([w0[ii], w1[ii], w2[ii]], 1) / zz).sum(1)
            depth = 1.0 / iz
            pid = py[ii] * W + px[ii]
            cmin = torch.full((npix,), float("inf"), device=dev)
            cmin.scatter_reduce_(0, pid, depth, reduce="amin", include_self=True)
            win = depth <= cmin[pid]
            pair = torch.arange(ii.numel(), device=dev)
            wsel = torch.full((npix,), -1, dtype=torch.long, device=dev)
            wsel.scatter_reduce_(0, pid[win], pair[win], reduce="amax", include_self=True)
            up = torch.nonzero((wsel >= 0) & (cmin < zbuf)).squeeze(1)
            wp = wsel[up]
            zbuf[up] = depth[wp]
            best[up] = fidx[loc[ii[wp]]]
        start = end
    return best, zbuf


def render_mesh(verts, faces, cam: Camera):
    """Differentiable mesh depth and camera-space face normals for one camera."""
    P = cam.width * cam.height
    dev = verts.device
    vc = verts @ cam.R.T + cam.t
    best, _ = raster_ids(vc.detach(), faces, cam)
    pix = torch.nonzero(best >= 0).squeeze(1)
    depth = torch.zeros(P, device=dev)
    normal = torch.zeros(P, 3, device=dev)
    mask = torch.zeros(P, dtype=torch.bool, device=dev)
    if pix.numel() == 0:
        return depth, normal, mask
    tri = vc[faces[best[pix]]]  # (M, 3, 3)
    z = tri[..., 2].clamp_min(1e-6)
    u = cam.fx * tri[..., 0] / z + cam.cx
    v = cam.fy * tri[..., 1] / z + cam.cy
    pxc = (pix % cam.width).float() + 0.5
    pyc = torch.div(pix, cam.width, rounding_mode="floor").float() + 0.5
    area = (u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (u[:, 2] - u[:, 0]) * (v[:, 1] - v[:, 0])
    area = torch.where(area.abs() > 1e-12, area, torch.full_like(area, 1e-12))
    w0 = ((u[:, 1] - pxc) * (v[:, 2] - pyc) - (u[:, 2] - pxc) * (v[:, 1] - pyc)) / area
    w1 = ((u[:, 2] - pxc) * (v[:, 0] - pyc) - (u[:, 0] - pxc) * (v[:, 2] - pyc)) / area
    w2 = 1.0 - w0 - w1
    iz = w0 / z[:, 0] + w1 / z[:, 1] + w2 / z[:, 2]
    d = 1.0 / iz.clamp_min(1e-6)
    n = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)
    n = n * torch.where((n * tri.mean(1)).sum(1, keepdim=True) > 0, -1.0, 1.0)
    depth = depth.index_put((pix,), d)
    normal = normal.index_put((pix,), n)
    mask[pix] = True
    return depth, normal, mask


# ---------------------------------------------------------------------------
# Depth fusion, occupancy labels, TSDF grid
# ---------------------------------------------------------------------------


def _project_nearest(points, cam: Camera):
    pc = points @ cam.R.T + cam.t
    z = pc[:, 2]
    zs = z.clamp_min(1e-6)
    px = torch.floor(cam.fx * pc[:, 0] / zs + cam.cx).long()
    py = torch.floor(cam.fy * pc[:, 1] / zs + cam.cy).long()
    inimg = (z > NEAR) & (px >= 0) & (px < cam.width) & (py >= 0) & (py < cam.height)
    pid = (py.clamp(0, cam.height - 1) * cam.width + px.clamp(0, cam.width - 1))
    return z, pid, inimg


@torch.no_grad()
def depth_fusion_sdf(points, cams, depths, valids, trunc: float, chunk: int = 2_000_000):
    """Truncated SDF at points, averaged over views (MILo's depth-fusion initialisation).

    Pixels without Gaussian coverage count as infinitely far (free space).
    Returns values in [-1, 1]; points never observed keep -1.
    """
    out = []
    for s in range(0, points.shape[0], chunk):
        p = points[s : s + chunk]
        tsdf = -torch.ones(p.shape[0], device=p.device)
        wsum = torch.zeros(p.shape[0], device=p.device)
        for cam, dmap, vmap in zip(cams, depths, valids):
            z, pid, inimg = _project_nearest(p, cam)
            d = dmap[pid]
            has = vmap[pid]
            sdf = torch.where(has, ((d - z) / trunc).clamp(max=1.0), torch.ones_like(z))
            ok = inimg & (sdf >= -1.0)
            neww = wsum + 1.0
            upd = (tsdf * wsum + sdf) / neww
            tsdf = torch.where(ok, upd, tsdf)
            wsum = torch.where(ok, neww, wsum)
        out.append(tsdf)
    return torch.cat(out, 0)


@torch.no_grad()
def mesh_occupancy_labels(points, verts, faces, cams, trunc: float = 1.0):
    """1 for points behind the mesh in every view that sees them (official binary fusion)."""
    label = torch.ones(points.shape[0], device=points.device)
    for cam in cams:
        vc = verts @ cam.R.T + cam.t
        _, zbuf = raster_ids(vc, faces, cam)
        z, pid, inimg = _project_nearest(points, cam)
        sdf = zbuf[pid] - z
        ok = inimg & (sdf >= -trunc)
        behind = (sdf < 0).float()
        label = torch.where(ok, torch.minimum(label, behind), label)
    return label


def kuhn_tets(nx: int, ny: int, nz: int, device) -> torch.Tensor:
    ix, iy, iz = torch.meshgrid(torch.arange(nx - 1, device=device), torch.arange(ny - 1, device=device),
                                torch.arange(nz - 1, device=device), indexing="ij")
    ix, iy, iz = ix.reshape(-1), iy.reshape(-1), iz.reshape(-1)

    def vid(dx, dy, dz):
        return ((ix + dx) * ny + (iy + dy)) * nz + (iz + dz)

    c = [vid(0, 0, 0), vid(1, 0, 0), vid(1, 1, 0), vid(0, 1, 0), vid(0, 0, 1), vid(1, 0, 1), vid(1, 1, 1), vid(0, 1, 1)]
    order = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
    return torch.cat([torch.stack([c[a], c[b], c[d], c[e]], 1) for a, b, d, e in order], 0)


@torch.no_grad()
def tsdf_grid_mesh(cams, depths, valids, lo, hi, voxel: float, trunc_voxels: float = 3.0):
    """Post-hoc TSDF fusion of rendered depth maps on a regular grid + marching tetrahedra."""
    dev = depths[0].device
    lo = torch.as_tensor(lo, dtype=torch.float32, device=dev)
    hi = torch.as_tensor(hi, dtype=torch.float32, device=dev)
    n = torch.ceil((hi - lo) / voxel).long() + 1
    nx, ny, nz = (int(v) for v in n)
    gx = lo[0] + voxel * torch.arange(nx, device=dev)
    gy = lo[1] + voxel * torch.arange(ny, device=dev)
    gz = lo[2] + voxel * torch.arange(nz, device=dev)
    X, Y, Z = torch.meshgrid(gx, gy, gz, indexing="ij")
    pts = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)
    sdf = depth_fusion_sdf(pts, cams, depths, valids, trunc=trunc_voxels * voxel)
    tets = kuhn_tets(nx, ny, nz, dev)
    verts, faces, _, _ = marching_tets(pts, tets, sdf, torch.zeros_like(sdf))
    return compact(verts, faces)
