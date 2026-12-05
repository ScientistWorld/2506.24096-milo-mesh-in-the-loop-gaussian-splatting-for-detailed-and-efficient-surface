#!/usr/bin/env python3
"""MILo: mesh-in-the-loop Gaussian splatting, at benchmark scale.

Per scene (posed RGB views in data/scenes/<split>/<id>/):

1. 3DGS optimisation from a random initialisation with adaptive densification
   and the photometric loss only (paper: iterations 0-3000).
2. Volumetric loss L_vol = 0.8 L1 + 0.2 D-SSIM + 0.05 L_N (depth-normal
   consistency) while pruning continues (paper: 3000-8000).
3. Importance-weighted sampling of Gaussians (Mini-Splatting2 blending
   weights). Base model: all other Gaussians are removed and every remaining
   Gaussian spawns 9 pivots. Dense model: all Gaussians are kept and only the
   sampled ones spawn pivots.
4. Mesh-in-the-loop optimisation (paper: 8000-18000): at every iteration the
   pivots are recomputed from the Gaussians, marching tetrahedra on their
   Delaunay tetrahedralisation (updated periodically) with learnable per-pivot
   SDF values extracts a mesh, and L = L_vol + 0.05 L_MD + 0.05 L_MN
   + 0.005 L_erosion + 0.005 L_interior is back-propagated to Gaussians and
   SDFs. SDFs are (re)initialised by depth fusion with periodic EMA resets
   (official code: until 13001/18000 of the schedule; here until the end, see
   --official-reset-stop); occupancy labels for L_interior are refreshed
   periodically. The large-edge filter caps the pivot scale it uses
   (--max-pivot-scale-frac).
5. The final mesh is extracted from the final Gaussians and learned SDFs.

With --baselines the same run also produces the post-hoc baselines from a
branch that shares steps 1-3 but continues with L_vol only (no mesh in the
loop) for the same number of iterations:
  posthoc_delaunay: Gaussian pivots + Delaunay + depth-fusion SDF + marching
                    tetrahedra, extracted once after training;
  posthoc_tsdf:     TSDF fusion of the rendered depth maps on a regular grid.

The schedule is the paper's, scaled by --schedule-scale (default 1/4 of the
18k-iteration schedule).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from method.milo_core import mesh_ops as M  # noqa: E402
from method.milo_core.gaussians import GaussianModel, depth_to_normal, make_camera, render, ssim  # noqa: E402

PAPER = {"densify_end": 3000, "mesh_start": 8000, "total": 18000, "delaunay_every": 500,
         "sdf_reset_every": 500, "sdf_reset_stop": 13001, "labels_every": 200}


def load_scene(scene_dir: Path, device):
    meta = json.loads((scene_dir / "cameras.json").read_text())
    cams, imgs = [], []
    for fr in meta["frames"]:
        w2c = np.asarray(fr["world_to_camera"], dtype=np.float64)
        cams.append(make_camera(w2c[:, :3], w2c[:, 3], meta["fx"], meta["fy"], meta["cx"], meta["cy"],
                                meta["width"], meta["height"], device))
        img = np.asarray(Image.open(scene_dir / fr["file"]).convert("RGB"), dtype=np.float32) / 255.0
        imgs.append(torch.tensor(img, device=device).reshape(-1, 3))
    bg = torch.tensor(meta["background_rgb"], dtype=torch.float32, device=device)
    return meta, cams, imgs, bg


def init_model(meta, args, rng, device, ext):
    from scipy.spatial import cKDTree

    sb = meta["scene_bounds"]
    n = args.n_init
    r = sb["platform_radius"] * np.sqrt(rng.random(n))
    th = 2 * math.pi * rng.random(n)
    z = sb["floor_z"] + sb["max_height"] * rng.random(n)
    pts = np.stack([r * np.cos(th), r * np.sin(th), z], 1)
    d, _ = cKDTree(pts).query(pts, k=4)
    s = np.clip(d[:, 1:].mean(1), 0.01, 0.1)
    lrs = {"means": args.lr_means * ext, "log_scales": args.lr_scales, "quats": args.lr_quats,
           "color_logits": args.lr_colors, "opacity_logits": args.lr_opacity}
    means = torch.tensor(pts, dtype=torch.float32, device=device)
    scales = torch.tensor(s, dtype=torch.float32, device=device)[:, None].repeat(1, 3)
    return GaussianModel(means, scales, args.min_scale, lrs)


def photometric(out, gt, cam):
    rgb = out["rgb"]
    H, W = cam.height, cam.width
    l1 = (rgb - gt).abs().mean()
    dssim = 1.0 - ssim(rgb.T.reshape(3, H, W), gt.T.reshape(3, H, W))
    return 0.8 * l1 + 0.2 * dssim


def normal_reg(out, cam):
    dn = depth_to_normal(out["median"], cam) * out["acc"].detach()[:, None]
    return (1.0 - (out["normal"] * dn).sum(1)).mean()


@torch.no_grad()
def accumulate_screen_grad(model, out, cam):
    mu = out["mu"]
    if mu.grad is None or out["order"].numel() == 0:
        return
    o = out["order"]
    g = mu.grad[o, :2].norm(dim=1) * (mu[o, 2] / cam.fx) * (cam.width / 2.0)
    model.grad_accum[o] += g
    model.grad_count[o] += 1


@torch.no_grad()
def densify(model, ext, args, gen):
    avg = model.grad_accum / model.grad_count.clamp_min(1)
    cand = torch.nonzero(avg >= args.densify_grad).squeeze(1)
    room = args.n_max - model.n
    if room <= 0 or cand.numel() == 0:
        return 0
    max_new = min(room, int(args.max_growth * model.n))
    if cand.numel() > max_new:
        cand = cand[torch.topk(avg[cand], max_new).indices]
    scales = model.scales()
    big = scales[cand].max(1).values > args.percent_dense * ext
    cl, sp = cand[~big], cand[big]
    rots = model.rotations()
    new = {k: [] for k in model.names}
    for k in model.names:
        new[k].append(getattr(model, k).data[cl])
    for _ in range(2):
        off = torch.einsum("nij,nj->ni", rots[sp], scales[sp] * torch.randn(sp.numel(), 3, device=scales.device, generator=gen))
        new["means"].append(model.means.data[sp] + off)
        new["log_scales"].append(torch.log((scales[sp] / 1.6 - model.min_scale).clamp_min(1e-4)))
        for k in ("quats", "color_logits", "opacity_logits"):
            new[k].append(getattr(model, k).data[sp])
    n_old = model.n
    model.append({k: torch.cat(v, 0) for k, v in new.items()})
    keep = torch.ones(model.n, dtype=torch.bool, device=scales.device)
    keep[sp] = False
    model.prune(keep)
    return model.n - n_old


@torch.no_grad()
def prune(model, ext):
    keep = (model.opacities() > 0.005) & (model.scales().max(1).values < 0.1 * ext)
    if not bool(keep.all()):
        model.prune(keep)


@torch.no_grad()
def importance(model, cams, bg):
    imp = torch.zeros(model.n, device=model.means.device)
    for cam in cams:
        out = render(model, cam, bg, need_importance=True)
        if out["order"].numel():
            imp[out["order"]] += out["weights"]
    return imp


@torch.no_grad()
def depth_maps(model, cams, bg, subset=None):
    depths, valids = [], []
    for cam in cams:
        out = render(model, cam, bg, subset=subset)
        depths.append(out["median"].detach())
        valids.append((out["acc"] > 0.5) & out.get("median_valid", out["acc"] > 0.5))
    return depths, valids


@torch.no_grad()
def save_gaussians(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, means=model.means.detach().cpu().numpy(), scales=model.scales().detach().cpu().numpy(),
             rotations=model.rotations().detach().cpu().numpy(), opacities=model.opacities().detach().cpu().numpy())


def save_mesh(verts, faces, path: Path):
    import trimesh

    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(verts.detach().cpu().numpy().astype(np.float64), faces.detach().cpu().numpy(),
                    process=False).export(str(path))


@torch.no_grad()
def save_preview(verts, faces, cams, imgs, path: Path):
    tiles = []
    light = torch.tensor([0.4, -0.3, -0.85], device=verts.device)
    light = light / light.norm()
    for i in (0, 7, 15):
        cam = cams[i]
        H, W = cam.height, cam.width
        img = torch.zeros(H * W, 3, device=verts.device)
        if faces.numel():
            vc = verts @ cam.R.T + cam.t
            best, _ = M.raster_ids(vc, faces, cam)
            tri = vc[faces]
            n = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
            n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)
            shade = 0.25 + 0.75 * (n @ light).abs()
            hit = best >= 0
            img[hit] = shade[best[hit]][:, None] * torch.tensor([0.92, 0.9, 0.85], device=verts.device)
        tiles.append(torch.cat([imgs[i].reshape(H, W, 3), img.reshape(H, W, 3)], 0))
    arr = (torch.cat(tiles, 1).clamp(0, 1) * 255).byte().cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


class Schedule:
    def __init__(self, scale: float):
        self.densify_end = int(round(PAPER["densify_end"] * scale))
        self.mesh_start = int(round(PAPER["mesh_start"] * scale))
        self.total = int(round(PAPER["total"] * scale))
        self.delaunay_every = max(1, int(round(PAPER["delaunay_every"] * scale)))
        self.sdf_reset_every = max(1, int(round(PAPER["sdf_reset_every"] * scale)))
        self.sdf_reset_stop = int(round(PAPER["sdf_reset_stop"] * scale))
        self.labels_every = max(1, int(round(PAPER["labels_every"] * scale)))


def means_lr(it, total, base, final):
    t = min(max(it / max(total, 1), 0.0), 1.0)
    return math.exp((1 - t) * math.log(base) + t * math.log(final))


def gaussian_phase(model, cams, imgs, bg, sched, args, ext, gen, rng, log, it_from, it_to,
                   densify_on=True, mesh_branch=None):
    """Steps it_from..it_to-1 of Gaussian optimisation (optionally with the mesh loop)."""
    n_views = len(cams)
    perm = []
    for it in range(it_from, it_to):
        if not perm:
            perm = list(rng.permutation(n_views))
        vi = perm.pop()
        cam, gt = cams[vi], imgs[vi]
        model.set_lr("means", means_lr(it, sched.total, args.lr_means * ext, args.lr_means * ext * 0.01))
        track = densify_on and it < sched.densify_end
        out = render(model, cam, bg, keep_screen_grad=track)
        loss = photometric(out, gt, cam)
        terms = {"photo": loss.detach()}
        if it >= sched.densify_end:
            ln = normal_reg(out, cam)
            loss = loss + args.lambda_n * ln
            terms["normal"] = ln.detach()
        if mesh_branch is not None:
            mloss, mterms = mesh_branch.step(it, model, out, cam)
            loss = loss + mloss
            terms.update(mterms)
        model.opt.zero_grad(set_to_none=True)
        if mesh_branch is not None:
            mesh_branch.opt.zero_grad(set_to_none=True)
        loss.backward()
        if track:
            accumulate_screen_grad(model, out, cam)
        model.opt.step()
        if mesh_branch is not None:
            mesh_branch.opt.step()
        if densify_on and it < sched.mesh_start and it > 0 and it % args.densify_every == 0:
            added = 0
            if it < sched.densify_end:
                added = densify(model, ext, args, gen)
            prune(model, ext)
            log.setdefault("densify", []).append({"it": it, "added": added, "n": model.n})
        if it % args.log_every == 0 or it == it_to - 1:
            entry = {"it": it, "n": model.n, "loss": float(loss), **{k: float(v) for k, v in terms.items()}}
            log.setdefault("history", []).append(entry)
            print(json.dumps(entry), flush=True)


class MeshBranch:
    """State of the mesh-in-the-loop optimisation (pivots, tetrahedra, SDFs, labels)."""

    def __init__(self, model, pidx, cams, bg, sched, args, ext, log):
        self.pidx = pidx
        self.k = int(pidx.numel())
        self.ratio = self.k / model.n
        self.cams, self.bg, self.sched, self.args, self.ext, self.log = cams, bg, sched, args, ext, log
        dev = model.means.device
        self.base = torch.zeros(self.k, 9, device=dev)
        self.shift = torch.nn.Parameter(torch.zeros(self.k, 9, device=dev))
        self.opt = torch.optim.Adam([self.shift], lr=args.lr_sdf, eps=1e-15)
        self.tets = None
        self.labels = None
        self.trunc = args.trunc_px * (sum(float(c.center.norm()) for c in cams) / len(cams)) / cams[0].fx
        # Depth of the (infinitely far) background, used as the Gaussian depth of
        # pixels the Gaussians leave empty when --bg-far-depth is set.
        self.far = 2.0 * max(float(c.center.norm()) for c in cams)
        self.max_pscale = args.max_pivot_scale_frac * ext if args.max_pivot_scale_frac > 0 else None
        self.stats = {"delaunay_s": 0.0, "fusion_s": 0.0, "labels_s": 0.0, "faces": []}

    def pivots(self, model):
        idx = self.pidx
        return M.extract_pivots(model.means[idx], model.scales()[idx], model.rotations()[idx], self.ratio)

    @torch.no_grad()
    def reset_sdf(self, model, pivots, first):
        t0 = time.time()
        depths, valids = depth_maps(model, self.cams, self.bg)
        sdf = M.depth_fusion_sdf(pivots.detach(), self.cams, depths, valids, self.trunc)
        base_occ = M.unflatten_pivot_values(M.sdf_to_occupancy(sdf), self.k).clamp(0.005, 0.995)
        base_logit = torch.logit(base_occ)
        if first:
            new_occ = base_occ
        else:
            cur = torch.sigmoid(self.base + self.shift)
            new_occ = (self.args.sdf_ema * base_occ + (1 - self.args.sdf_ema) * cur).clamp(0.005, 0.995)
        self.base = base_logit
        self.shift.data = torch.logit(new_occ) - base_logit
        self.stats["fusion_s"] += time.time() - t0

    def sdf(self):
        return M.occupancy_to_sdf(torch.sigmoid(M.flatten_pivot_values(self.base + self.shift)))

    def step(self, it, model, out, cam):
        j = it - self.sched.mesh_start
        pivots, pscale = self.pivots(model)
        if self.tets is None or j % self.sched.delaunay_every == 0:
            t0 = time.time()
            self.tets = M.delaunay(pivots)
            self.stats["delaunay_s"] += time.time() - t0
        if j == 0 or (j % self.sched.sdf_reset_every == 0 and it < self.sched.sdf_reset_stop):
            self.reset_sdf(model, pivots, first=(j == 0))
        sdf = self.sdf()
        verts, faces, ep, es = M.marching_tets(pivots, self.tets, sdf, pscale)
        faces = M.filter_large_edges(faces, ep, es, self.max_pscale)
        if self.labels is None or j % self.sched.labels_every == 0:
            t0 = time.time()
            self.labels = M.mesh_occupancy_labels(pivots.detach(), verts.detach(), faces, self.cams)
            self.stats["labels_s"] += time.time() - t0
        terms = {}
        logits = M.flatten_pivot_values(self.base + self.shift)
        loss = torch.zeros((), device=pivots.device)
        if faces.numel():
            mdepth, mnormal, mmask = M.render_mesh(verts, faces, cam)
            gvalid = (out["acc"] > 0.5) & out["median_valid"]
            mask = (mmask & gvalid).float()
            if self.args.bg_far_depth:
                # L_MD over every rasterised mesh pixel; where the Gaussians are
                # empty the Gaussian depth is that of the far background.
                target = torch.where(gvalid, out["median"], torch.full_like(out["median"], self.far))
                l_md = (torch.log1p((mdepth - target).abs() / self.ext) * mmask.float()).mean()
            else:
                l_md = (torch.log1p((mdepth - out["median"]).abs() / self.ext) * mask).mean()
            gn = depth_to_normal(out["median"], cam)
            l_mn = ((1.0 - (mnormal * gn).sum(1).abs()) * mask).mean()
            loss = loss + self.args.lambda_md * l_md + self.args.lambda_mn * l_mn
            terms.update({"mesh_depth": l_md.detach(), "mesh_normal": l_mn.detach(), "faces": faces.shape[0]})
        if self.args.lambda_erosion > 0:
            occ_c = torch.sigmoid((self.base + self.shift)[:, 8])
            l_er = (0.5 - occ_c).clamp_min(0.0).mean()
            loss = loss + self.args.lambda_erosion * l_er
            terms["erosion"] = l_er.detach()
        if self.args.lambda_interior > 0:
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, self.labels, reduction="none")
            l_in = (bce * (self.labels > 0.5).float()).mean()
            loss = loss + self.args.lambda_interior * l_in
            terms["interior"] = l_in.detach()
        return loss, terms

    @torch.no_grad()
    def final_mesh(self, model):
        pivots, pscale = self.pivots(model)
        tets = M.delaunay(pivots)
        verts, faces, ep, es = M.marching_tets(pivots, tets, self.sdf(), pscale)
        faces = M.filter_large_edges(faces, ep, es, self.max_pscale)
        return M.compact(verts, faces)


@torch.no_grad()
def posthoc_delaunay_mesh(model, pidx, ratio, cams, bg, trunc, max_pscale=None):
    pivots, pscale = M.extract_pivots(model.means[pidx], model.scales()[pidx], model.rotations()[pidx], ratio)
    depths, valids = depth_maps(model, cams, bg)
    sdf = M.depth_fusion_sdf(pivots, cams, depths, valids, trunc)
    tets = M.delaunay(pivots)
    verts, faces, ep, es = M.marching_tets(pivots, tets, sdf, pscale)
    faces = M.filter_large_edges(faces, ep, es, max_pscale)
    return M.compact(verts, faces)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene-dir", required=True)
    p.add_argument("--out-root", default=str(ROOT / "outputs/meshes"))
    p.add_argument("--aux-root", default=str(ROOT / "outputs/aux"))
    p.add_argument("--method-name", default="milo")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--schedule-scale", type=float, default=0.25)
    p.add_argument("--n-init", type=int, default=3000)
    p.add_argument("--n-max", type=int, default=9000)
    p.add_argument("--n-pivot-gaussians", type=int, default=3000)
    p.add_argument("--dense", action="store_true", help="paper's dense model: keep all Gaussians, sample pivots")
    p.add_argument("--min-scale", type=float, default=0.004)
    p.add_argument("--lr-means", type=float, default=1.6e-4)
    p.add_argument("--lr-scales", type=float, default=0.005)
    p.add_argument("--lr-quats", type=float, default=0.001)
    p.add_argument("--lr-colors", type=float, default=0.01)
    p.add_argument("--lr-opacity", type=float, default=0.05)
    p.add_argument("--lr-sdf", type=float, default=0.025)
    p.add_argument("--densify-every", type=int, default=100)
    p.add_argument("--densify-grad", type=float, default=0.0003)
    p.add_argument("--percent-dense", type=float, default=0.01)
    p.add_argument("--max-growth", type=float, default=0.5)
    p.add_argument("--lambda-n", type=float, default=0.05)
    p.add_argument("--lambda-md", type=float, default=0.05)
    p.add_argument("--lambda-mn", type=float, default=0.05)
    p.add_argument("--lambda-erosion", type=float, default=0.005)
    p.add_argument("--lambda-interior", type=float, default=0.005)
    p.add_argument("--sdf-ema", type=float, default=0.4)
    p.add_argument("--trunc-px", type=float, default=2.0, help="depth-fusion truncation in pixel footprints")
    p.add_argument("--max-pivot-scale-frac", type=float, default=0.02,
                   help="cap on the pivot scale used by the large-edge filter, as a fraction of the camera extent (0 = no cap)")
    p.add_argument("--official-reset-stop", action="store_true",
                   help="stop the periodic EMA depth-fusion SDF resets at 13001/18000 of the schedule (official "
                        "MILo); by default they continue until the last iteration")
    p.add_argument("--bg-far-depth", action="store_true",
                   help="apply L_MD on mesh pixels over empty background too (target = far background depth)")
    p.add_argument("--baselines", action="store_true")
    p.add_argument("--fused-extra", default="", help="also write the post-hoc (depth-fused SDF) mesh of the final MILo Gaussians under this name")
    p.add_argument("--tsdf-voxel", type=float, default=0.025)
    p.add_argument("--extra-tsdf", default="", help="comma list voxel:name of additional TSDF extractions")
    p.add_argument("--log-every", type=int, default=250)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    scene_dir = Path(args.scene_dir)
    sid = scene_dir.name
    meta, cams, imgs, bg = load_scene(scene_dir, device)
    centers = torch.stack([c.center for c in cams])
    ext = 1.1 * float((centers - centers.mean(0)).norm(dim=1).max())
    sched = Schedule(args.schedule_scale)
    if not args.official_reset_stop:
        # Deviation from the official schedule (resets stop at 13001/18000): at
        # this Gaussian count the free SDF phase lets Adam drift the learned
        # SDFs into spurious surface layers, so the EMA resets continue to the end.
        sched.sdf_reset_stop = sched.total
    log = {"scene": sid, "method": args.method_name, "args": vars(args), "schedule": vars(sched), "ext": ext,
           "timings": {}}
    aux = Path(args.aux_root)
    t_start = time.time()

    model = init_model(meta, args, rng, device, ext)
    gaussian_phase(model, cams, imgs, bg, sched, args, ext, gen, rng, log, 0, sched.mesh_start)
    log["timings"]["shared_s"] = time.time() - t_start
    log["n_before_selection"] = model.n

    imp = importance(model, cams, bg)
    prob = imp.double().cpu().numpy()
    nz = int((prob > 0).sum())
    k = min(args.n_pivot_gaussians, nz)
    sel = np.sort(rng.choice(len(prob), size=k, replace=False, p=prob / prob.sum()))
    sel_t = torch.tensor(sel, dtype=torch.long, device=device)
    snap = model.snapshot() if args.baselines else None

    def select(model_):
        if args.dense:
            return sel_t
        keep = torch.zeros(model_.n, dtype=torch.bool, device=device)
        keep[sel_t] = True
        model_.prune(keep)
        return torch.arange(model_.n, device=device)

    # ---- MILo branch ---------------------------------------------------
    t0 = time.time()
    pidx = select(model)
    branch = MeshBranch(model, pidx, cams, bg, sched, args, ext, log)
    rng_a = np.random.default_rng(args.seed + 1)
    gaussian_phase(model, cams, imgs, bg, sched, args, ext, gen, rng_a, log, sched.mesh_start, sched.total,
                   densify_on=False, mesh_branch=branch)
    verts, faces = branch.final_mesh(model)
    save_mesh(verts, faces, Path(args.out_root) / args.method_name / f"{sid}.ply")
    save_preview(verts, faces, cams, imgs, aux / "previews" / args.method_name / f"{sid}.png")
    log["timings"]["mesh_branch_s"] = time.time() - t0
    log["mesh_branch_stats"] = {k: v for k, v in branch.stats.items() if k != "faces"}
    log["final"] = {"vertices": int(verts.shape[0]), "faces": int(faces.shape[0]), "gaussians": model.n,
                    "pivot_gaussians": branch.k}
    save_gaussians(model, aux / "gaussians" / args.method_name / f"{sid}.npz")
    if args.fused_extra:
        # Variant output: the final MILo Gaussians meshed post hoc (fresh depth-fused SDF)
        fv, ff = posthoc_delaunay_mesh(model, branch.pidx, branch.ratio, cams, bg, branch.trunc, branch.max_pscale)
        save_mesh(fv, ff, Path(args.out_root) / args.fused_extra / f"{sid}.ply")

    # ---- post-hoc baselines (no mesh in the loop) ---------------------
    if args.baselines:
        t0 = time.time()
        model.restore(snap)
        pidx_b = select(model)
        ratio_b = pidx_b.numel() / model.n
        rng_b = np.random.default_rng(args.seed + 1)
        gaussian_phase(model, cams, imgs, bg, sched, args, ext, gen, rng_b, log.setdefault("baseline_log", {}),
                       sched.mesh_start, sched.total, densify_on=False, mesh_branch=None)
        bv, bf = posthoc_delaunay_mesh(model, pidx_b, ratio_b, cams, bg, branch.trunc, branch.max_pscale)
        save_mesh(bv, bf, Path(args.out_root) / "posthoc_delaunay" / f"{sid}.ply")
        save_preview(bv, bf, cams, imgs, aux / "previews" / "posthoc_delaunay" / f"{sid}.png")
        depths, valids = depth_maps(model, cams, bg)
        lo = (-meta["scene_bounds"]["platform_radius"], -meta["scene_bounds"]["platform_radius"], -0.06)
        hi = (meta["scene_bounds"]["platform_radius"], meta["scene_bounds"]["platform_radius"],
              meta["scene_bounds"]["max_height"] + 0.06)
        tv, tf = M.tsdf_grid_mesh(cams, depths, valids, lo, hi, args.tsdf_voxel)
        save_mesh(tv, tf, Path(args.out_root) / "posthoc_tsdf" / f"{sid}.ply")
        save_preview(tv, tf, cams, imgs, aux / "previews" / "posthoc_tsdf" / f"{sid}.png")
        log["baselines"] = {"posthoc_delaunay": {"vertices": int(bv.shape[0]), "faces": int(bf.shape[0])},
                            "posthoc_tsdf": {"vertices": int(tv.shape[0]), "faces": int(tf.shape[0])}}
        for item in filter(None, args.extra_tsdf.split(",")):
            vox, name = item.split(":")
            ev, ef = M.tsdf_grid_mesh(cams, depths, valids, lo, hi, float(vox))
            save_mesh(ev, ef, Path(args.out_root) / name / f"{sid}.ply")
            log["baselines"][name] = {"vertices": int(ev.shape[0]), "faces": int(ef.shape[0])}
        save_gaussians(model, aux / "gaussians" / "posthoc_delaunay" / f"{sid}.npz")
        log["timings"]["baseline_branch_s"] = time.time() - t0

    log["timings"]["total_s"] = time.time() - t_start
    if torch.cuda.is_available():
        log["max_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (aux / "logs" / args.method_name).mkdir(parents=True, exist_ok=True)
    (aux / "logs" / args.method_name / f"{sid}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({"scene": sid, "final": log["final"], "timings": log["timings"],
                      "baselines": log.get("baselines")}), flush=True)


if __name__ == "__main__":
    main()
