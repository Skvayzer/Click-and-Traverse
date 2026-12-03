"""Contact-based foot locking of a levelled motion window (docs/cos_natural_motion.md, S3 fallback; NOT run on the data
until the user approves it after S3 seed 1).

Input: M [T, 36] qpos at 50 Hz (free joint xyz + wxyz quaternion + 29 joints), levelled like the COS v3 motions.

Planted-foot weights use the same rule as `scripts/cos_v3.motion_gates` (the skate metric of the S2 audit and the S3 gate):
sole-box bottom height relative to the clip's stance level, weight 2 - 2^(h / 3 cm) clipped to [0, 1], on consecutive
frame pairs. The weights are computed ONCE from the input motion and held fixed, so the optimiser cannot lower the metric
by lifting a planted foot (a separate term keeps planted soles at their input height).

Variables: per-frame joint offsets dq [T, 29] and pelvis position offsets dr [T, 3]; the pelvis orientation is kept.
Objective (each term scaled to O(1) at typical values):
  lock    sum_t,f w * |horizontal sole-centre velocity|^2 / sum w,           in (5 cm/s)^2
  height  sum_t,f w * (sole bottom - input sole bottom)^2 / sum w,           in (5 mm)^2
  floor   mean relu(floor - sole bottom)^2,                                    in (5 mm)^2
  pose    mean dq^2 in (0.05 rad)^2  +  mean dr^2 in (1 cm)^2
  smooth  mean (second difference of dq)^2 in (0.01 rad)^2  +  same for dr in (2 mm)^2
Joint offsets are projected onto the model's joint ranges after every step. Adam, full batch, CPU by default.
A window whose measured skate (fresh weights) does not drop is returned unchanged (info['rejected']).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

DT = 0.02
PHYS_FLOOR = -0.010


@dataclass
class FootLockConfig:
    iters: int = 300
    lr: float = 0.01
    w_lock: float = 1.0
    w_height: float = 1.0
    w_floor: float = 1.0
    w_pose: float = 0.05
    w_root: float = 0.05
    w_smooth: float = 0.2
    extra: dict = field(default_factory=dict)


def sole_state(G, M, sole_ix):
    """Sole-box centres [T, 2, 3] and bottoms [T, 2] (centre z - half height, as motion_gates) of qpos M [T, 36] (torch)."""
    world, _ = G.primitives(M)
    cen = world["centers"][:, sole_ix]
    hz = G.compiled["half_sizes"][sole_ix][:, 2]
    return cen, cen[..., 2] - hz[None]


def planted_weights(bottom):
    """motion_gates' planted weights on frame pairs [T-1, 2] from sole bottoms [T, 2] (numpy)."""
    low = bottom - PHYS_FLOOR
    low = low - max(0.0, float(np.percentile(low.min(1), 5)))
    hm = np.maximum(low[1:], low[:-1])
    return np.clip(2 - np.power(2.0, np.clip(hm, 0, None) / 0.03), 0, 1)


def skate_of(cen, w):
    """motion_gates' skate (m/s): weighted mean horizontal sole-centre speed; cen [T, 2, 3], w [T-1, 2] (numpy)."""
    v = np.linalg.norm(np.diff(cen[..., :2], axis=0), axis=-1) / DT
    return float((w * v).sum() / max(1e-6, w.sum())) if w.sum() > 0 else 0.0


class FootLocker:
    def __init__(self, G=None, cfg: FootLockConfig | None = None):
        if G is None:
            from cat_mjlab.exact_geometry import ExactGeometry
            G = ExactGeometry()
        self.G, self.cfg = G, cfg or FootLockConfig()
        names = G.shape_names
        self.sole_ix = [names.index(f"{s}_sole") for s in ("left", "right")]
        m = G.model
        jr = np.asarray(m.jnt_range[1:1 + 29], np.float64)          # hinge joints after the free joint
        lim = np.asarray(m.jnt_limited[1:1 + 29], bool) if hasattr(m, "jnt_limited") else np.ones(29, bool)
        lo = np.where(lim, jr[:, 0], -np.inf); hi = np.where(lim, jr[:, 1], np.inf)
        self.lo = torch.as_tensor(lo, dtype=torch.float32); self.hi = torch.as_tensor(hi, dtype=torch.float32)

    @torch.no_grad()
    def measure(self, M):
        """Skate (m/s, fresh weights as motion_gates) and planted weight mass of M [T, 36] (numpy)."""
        cen, bot = sole_state(self.G, torch.as_tensor(M, dtype=torch.float32), self.sole_ix)
        cen, bot = cen.numpy().astype(np.float64), bot.numpy().astype(np.float64)
        w = planted_weights(bot)
        return dict(skate=skate_of(cen, w), planted=float(w.sum()))

    def __call__(self, M):
        """M [T, 36] numpy -> (cleaned M [T, 36] float64, info dict)."""
        c = self.cfg
        M0 = torch.as_tensor(np.asarray(M, np.float64), dtype=torch.float32)
        T = len(M0)
        with torch.no_grad():
            cen0, bot0 = sole_state(self.G, M0, self.sole_ix)
            w = torch.as_tensor(planted_weights(bot0.numpy().astype(np.float64)), dtype=torch.float32)   # [T-1, 2]
            wpair = torch.maximum(torch.cat((w, w[-1:])), torch.cat((w[:1], w)))                       # per frame [T, 2]
        before = self.measure(M0.numpy())
        if T < 3 or float(w.sum()) <= 0:
            return np.asarray(M, np.float64), dict(before=before, after=before, iters=0, rejected=False, dq_mean=0.0, dq_max=0.0,
                                                   dr_max=0.0)
        dq = torch.zeros((T, 29), requires_grad=True)
        dr = torch.zeros((T, 3), requires_grad=True)
        opt = torch.optim.Adam([dq, dr], lr=c.lr)
        sw, swp = w.sum().clamp_min(1e-6), wpair.sum().clamp_min(1e-6)
        q0, r0 = M0[:, 7:], M0[:, :3]
        hist = []
        for it in range(c.iters):
            q = torch.cat((r0 + dr, M0[:, 3:7], q0 + dq), -1)
            cen, bot = sole_state(self.G, q, self.sole_ix)
            v2 = ((cen[1:, :, :2] - cen[:-1, :, :2]) / DT).pow(2).sum(-1)                 # [T-1, 2]
            lock = (w * v2).sum() / sw / 0.05 ** 2
            height = (wpair * (bot - bot0).pow(2)).sum() / swp / 0.005 ** 2
            floor = torch.relu(PHYS_FLOOR - bot).pow(2).mean() / 0.005 ** 2
            pose = dq.pow(2).mean() / 0.05 ** 2 + dr.pow(2).mean() / 0.01 ** 2
            smooth = (dq[2:] - 2 * dq[1:-1] + dq[:-2]).pow(2).mean() / 0.01 ** 2 \
                + (dr[2:] - 2 * dr[1:-1] + dr[:-2]).pow(2).mean() / 0.002 ** 2
            loss = c.w_lock * lock + c.w_height * height + c.w_floor * floor + c.w_pose * pose + c.w_smooth * smooth
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                dq.copy_(torch.minimum(torch.maximum(q0 + dq, self.lo), self.hi) - q0)
            if it == 0 or it == c.iters - 1:
                hist.append(dict(it=it, loss=float(loss), lock=float(lock), height=float(height), floor=float(floor),
                                 pose=float(pose), smooth=float(smooth)))
        with torch.no_grad():
            out = torch.cat((r0 + dr, M0[:, 3:7], q0 + dq), -1).numpy().astype(np.float64)
        info = dict(before=before, after=self.measure(out), iters=c.iters, terms=hist, rejected=False,
                    dq_mean=float(dq.detach().abs().mean()), dq_max=float(dq.detach().abs().max()),
                    dr_max=float(dr.detach().abs().max()))
        if info["after"]["skate"] >= before["skate"]:
            # the fresh planted weights of the result can differ from the held ones (a swing foot lowered into stance):
            # never return a window whose measured skate did not drop
            info.update(rejected=True, after=before, dq_mean=0.0, dq_max=0.0, dr_max=0.0)
            return np.asarray(M, np.float64), info
        return out, info
