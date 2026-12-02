"""3D Gaussian Splatting model and a differentiable, occlusion-aware renderer.

Pure PyTorch, dense over (pixels x Gaussians), which is affordable at the
benchmark's image size. Each Gaussian is evaluated exactly along each pixel
ray: the ray point of maximal density gives both the Gaussian's opacity
contribution and its depth (as in ray-traced Gaussian renderers such as the
ones RaDe-GS/GOF use for depth). Gaussians are alpha-composited front to back
after a per-view depth sort, as in 3DGS. A 0.3 pixel isotropic dilation plays
the role of the 3DGS low-pass filter.

The renderer returns RGB, accumulated opacity, expected and median depth, the
rendered Gaussian normal (shortest axis, camera facing) and per-Gaussian
blending weights (for importance sampling).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

NEAR = 0.05


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(-1, 3, 3)


@dataclass
class Camera:
    R: torch.Tensor  # world -> camera rotation (3, 3)
    t: torch.Tensor  # (3,)
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    rays: torch.Tensor  # (P, 3) camera-space ray directions with z = 1
    quad: torch.Tensor  # (P, 6) [dx^2, dy^2, 1, dx*dy, dx, dy]
    center: torch.Tensor  # (3,) camera centre in world space


def make_camera(R, t, fx, fy, cx, cy, width, height, device) -> Camera:
    R = torch.as_tensor(R, dtype=torch.float32, device=device)
    t = torch.as_tensor(t, dtype=torch.float32, device=device)
    jj, ii = torch.meshgrid(torch.arange(width, device=device), torch.arange(height, device=device), indexing="xy")
    dx = ((jj.float() + 0.5 - cx) / fx).reshape(-1)
    dy = ((ii.float() + 0.5 - cy) / fy).reshape(-1)
    rays = torch.stack([dx, dy, torch.ones_like(dx)], 1)
    quad = torch.stack([dx * dx, dy * dy, torch.ones_like(dx), dx * dy, dx, dy], 1)
    center = -R.T @ t
    return Camera(R, t, float(fx), float(fy), float(cx), float(cy), int(width), int(height), rays, quad, center)


class GaussianModel:
    """Gaussian parameters plus an Adam optimiser that supports pruning/appending."""

    names = ("means", "log_scales", "quats", "color_logits", "opacity_logits")

    def __init__(self, means: torch.Tensor, scales: torch.Tensor, min_scale: float, lrs: dict):
        n = means.shape[0]
        dev = means.device
        self.min_scale = min_scale
        self.means = torch.nn.Parameter(means.clone())
        self.log_scales = torch.nn.Parameter(torch.log((scales - min_scale).clamp_min(1e-4)))
        quats = torch.zeros((n, 4), device=dev)
        quats[:, 0] = 1.0
        self.quats = torch.nn.Parameter(quats)
        self.color_logits = torch.nn.Parameter(torch.zeros((n, 3), device=dev))
        self.opacity_logits = torch.nn.Parameter(torch.full((n, 1), math.log(0.1 / 0.9), device=dev))
        self.opt = torch.optim.Adam(
            [{"params": [getattr(self, k)], "lr": lrs[k], "name": k} for k in self.names], eps=1e-15
        )
        self.reset_stats()

    # -- activations -------------------------------------------------------
    @property
    def n(self) -> int:
        return self.means.shape[0]

    def scales(self) -> torch.Tensor:
        return self.min_scale + torch.exp(self.log_scales)

    def rotations(self) -> torch.Tensor:
        return quat_to_rotmat(self.quats)

    def colors(self) -> torch.Tensor:
        return torch.sigmoid(self.color_logits)

    def opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.opacity_logits)[:, 0]

    def set_lr(self, name: str, lr: float) -> None:
        for g in self.opt.param_groups:
            if g["name"] == name:
                g["lr"] = lr

    # -- optimiser surgery -------------------------------------------------
    def _swap(self, name: str, new_data: torch.Tensor, state_fn) -> None:
        for g in self.opt.param_groups:
            if g["name"] != name:
                continue
            old = g["params"][0]
            st = self.opt.state.pop(old, None)
            newp = torch.nn.Parameter(new_data)
            if st is not None:
                st["exp_avg"] = state_fn(st["exp_avg"])
                st["exp_avg_sq"] = state_fn(st["exp_avg_sq"])
                self.opt.state[newp] = st
            g["params"][0] = newp
            setattr(self, name, newp)

    def prune(self, keep: torch.Tensor) -> None:
        for k in self.names:
            self._swap(k, getattr(self, k).data[keep].clone(), lambda s: s[keep])
        self.reset_stats()

    def append(self, new: dict) -> None:
        for k in self.names:
            extra = new[k]
            self._swap(k, torch.cat([getattr(self, k).data, extra], 0),
                       lambda s, e=extra: torch.cat([s, torch.zeros_like(e)], 0))
        self.reset_stats()

    def reset_stats(self) -> None:
        dev = self.means.device
        self.grad_accum = torch.zeros(self.n, device=dev)
        self.grad_count = torch.zeros(self.n, device=dev)

    def snapshot(self) -> dict:
        state = {}
        for g in self.opt.param_groups:
            p = g["params"][0]
            st = self.opt.state.get(p)
            state[g["name"]] = (
                p.data.clone(),
                None if st is None else {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()},
                g["lr"],
            )
        return state

    def restore(self, snap: dict) -> None:
        for g in self.opt.param_groups:
            name = g["name"]
            data, st, lr = snap[name]
            old = g["params"][0]
            self.opt.state.pop(old, None)
            newp = torch.nn.Parameter(data.clone())
            if st is not None:
                self.opt.state[newp] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
            g["params"][0] = newp
            g["lr"] = lr
            setattr(self, name, newp)
        self.reset_stats()


def render(model: GaussianModel, cam: Camera, bg: torch.Tensor, subset: torch.Tensor | None = None,
           need_importance: bool = False, keep_screen_grad: bool = False) -> dict:
    """Render a Gaussian model from one camera (front-to-back alpha compositing)."""
    means = model.means if subset is None else model.means[subset]
    scales = model.scales() if subset is None else model.scales()[subset]
    rots = model.rotations() if subset is None else model.rotations()[subset]
    colors = model.colors() if subset is None else model.colors()[subset]
    opac = model.opacities() if subset is None else model.opacities()[subset]

    mu_all = means @ cam.R.T + cam.t
    if keep_screen_grad and mu_all.requires_grad:
        mu_all.retain_grad()
    z_all = mu_all[:, 2]
    zc = z_all.clamp_min(1e-6)
    u = cam.fx * mu_all[:, 0] / zc + cam.cx
    v = cam.fy * mu_all[:, 1] / zc + cam.cy
    W, H = cam.width, cam.height
    visible = (z_all > NEAR) & (u > -0.5 * W) & (u < 1.5 * W) & (v > -0.5 * H) & (v < 1.5 * H)
    vidx = torch.nonzero(visible).squeeze(1)
    order = vidx[torch.argsort(z_all[vidx].detach())]
    P = cam.rays.shape[0]
    dev = means.device
    if order.numel() == 0:
        zeros = torch.zeros(P, device=dev)
        return {"rgb": bg[None].expand(P, 3), "acc": zeros, "median": zeros, "expected": zeros,
                "median_valid": torch.zeros(P, dtype=torch.bool, device=dev),
                "normal": torch.zeros(P, 3, device=dev), "mu": mu_all, "order": order,
                "weights": torch.zeros(0, device=dev)}

    mu = mu_all[order]
    rc = cam.R[None] @ rots[order]  # Gaussian axes in camera space (columns)
    s = scales[order]
    dil2 = (0.3 * mu[:, 2:3].detach() / cam.fx) ** 2
    inv = 1.0 / (s * s + dil2)
    B = (rc * inv[:, None, :]) @ rc.transpose(1, 2)
    a = (B @ mu[:, :, None])[:, :, 0]
    c = (a * mu).sum(1)
    bvec = torch.stack([B[:, 0, 0], B[:, 1, 1], B[:, 2, 2], 2 * B[:, 0, 1], 2 * B[:, 0, 2], 2 * B[:, 1, 2]], 1)
    da = cam.rays @ a.T  # (P, n)
    dbd = cam.quad @ bvec.T  # (P, n)
    tstar = da / dbd
    maha = (c[None] - da * tstar).clamp_min(0.0)
    alpha = opac[order][None] * torch.exp(-0.5 * maha)
    alpha = alpha * (tstar > NEAR)
    alpha = alpha.clamp(max=0.99)
    alpha = alpha * (alpha > 1.0 / 255.0)
    log1m = torch.log1p(-alpha)
    cs = torch.cumsum(log1m, 1)
    T = torch.exp(cs - log1m)
    w = alpha * T
    acc = 1.0 - torch.exp(cs[:, -1])
    rgb = w @ colors[order] + (1.0 - acc)[:, None] * bg[None]
    expected = (w * tstar).sum(1) / acc.clamp_min(1e-6)
    med_mask = cs < math.log(0.5)
    has = med_mask.any(1)
    first = med_mask.float().argmax(1)
    median = tstar.gather(1, first[:, None])[:, 0] * has
    min_axis = s.argmin(1)
    nrm = rc[torch.arange(rc.shape[0], device=dev), :, min_axis]
    nrm = nrm * torch.where((nrm * mu).sum(1, keepdim=True) > 0, -1.0, 1.0)
    normal = w @ nrm
    out = {"rgb": rgb, "acc": acc, "median": median, "median_valid": has, "expected": expected,
           "normal": normal, "mu": mu_all, "order": order}
    if need_importance:
        out["weights"] = w.detach().sum(0)
    return out


def depth_to_normal(depth: torch.Tensor, cam: Camera) -> torch.Tensor:
    """Camera-space normals from finite differences of a depth map (camera facing)."""
    H, W = cam.height, cam.width
    X = (depth[:, None] * cam.rays).reshape(H, W, 3)
    dx = X[1:-1, 2:] - X[1:-1, :-2]
    dy = X[2:, 1:-1] - X[:-2, 1:-1]
    n = torch.cross(dy, dx, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    out = torch.zeros(H, W, 3, device=depth.device)
    out[1:-1, 1:-1] = n
    return out.reshape(-1, 3)


def _gauss_window(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None].repeat(3, 1, 1, 1)


def ssim(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """img: (3, H, W)."""
    win = _gauss_window(device=img1.device)
    x, y = img1[None], img2[None]
    mu1 = F.conv2d(x, win, padding=5, groups=3)
    mu2 = F.conv2d(y, win, padding=5, groups=3)
    s11 = F.conv2d(x * x, win, padding=5, groups=3) - mu1 ** 2
    s22 = F.conv2d(y * y, win, padding=5, groups=3) - mu2 ** 2
    s12 = F.conv2d(x * y, win, padding=5, groups=3) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return m.mean()
