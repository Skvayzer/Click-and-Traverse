"""Synthetic unit cases for step 1 (docs/cos_pf_v2.md): motions with a known cause.

(a) beam / duck      M = argmin_q J0(q; q0 = straight walk) + int Phi(q; beam) dt, stance feet fixed to the straight
                     walk's footholds, M >= 5 cm clear of the beam (forward optimal control with the same J0 / Phi as the
                     inverse problem; L-BFGS over the 35 generalized coordinates of every frame, TorchFK)
(b) pillar / detour  the straight walk re-placed along a leave-and-return path (lateral Gaussian bump) that clears a
                     pillar standing on the straight line
(c) straight walk    the straight walk of a different gait cycle (another person)
(d) arm clap         the straight walk with both arms clapping in front of the chest at 1 Hz for the whole window
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .geom import phi, rotz_t
from .kkt import Features, qpos_of, sole_corners, stance
from .motion import DT, PHYS_FLOOR, align_z, d_geo
from .pairs import PairSet


def straight_walk(kin, cyc, T=250, phase0=0.):
    v = cyc["stride"] / cyc["period"]
    pbar = np.stack([v * np.arange(T) * DT, np.zeros(T)], 1)
    D = d_geo(np.zeros((T, 36)), cyc, pbar, phase0)
    zs = float(np.median(kin.stance_sole(D)))
    D[:, 2] += PHYS_FLOOR - zs
    return D


def detour_walk(kin, cyc, T=300, amp=0.6, x_peak=2.5, sigma=0.55, phase0=0.):
    v = cyc["stride"] / cyc["period"]
    x = v * np.arange(T) * DT
    y = amp * np.exp(-0.5 * ((x - x_peak) / sigma) ** 2)
    # re-time so that the arc length grows at the cycle speed
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    tgt = v * np.arange(T) * DT
    xr = np.interp(tgt, s, x); yr = np.interp(tgt, s, y)
    pbar = np.stack([xr, yr], 1)
    D = d_geo(np.zeros((T, 36)), cyc, pbar, phase0)
    zs = float(np.median(kin.stance_sole(D)))
    D[:, 2] += PHYS_FLOOR - zs
    return D


def clap_walk(D, freq=1.0, depth=1.0):
    """Both arms swing forward and inward to meet in front of the chest, periodically for the whole window."""
    M = D.copy()
    T = len(M)
    a = 0.5 * (1 - np.cos(2 * np.pi * freq * np.arange(T) * DT))          # 0 .. 1 .. 0 each period
    # left arm qpos 22-28, right 29-35: shoulder pitch (forward = negative), roll (inward), elbow
    M[:, 22] += -1.2 * depth * a; M[:, 29] += -1.2 * depth * a
    M[:, 23] += -0.35 * depth * a; M[:, 30] += 0.35 * depth * a
    M[:, 25] += 0.6 * depth * a; M[:, 32] += 0.6 * depth * a
    return M


def boxes_tensors(boxes):
    c = torch.tensor([b["center"] for b in boxes], dtype=torch.float32)
    h = torch.tensor([b["half"] for b in boxes], dtype=torch.float32)
    R = rotz_t(torch.tensor([b["yaw"] for b in boxes], dtype=torch.float32))
    return c, R, h


def forward_solve_cont(geom, q0, boxes_seq, *, iters=120, **kw):
    """Continuation: solve the forward problem for a sequence of obstacle sets (e.g. a beam lowered from above the head
    to its final height), warm-starting each solve from the previous one. Started directly at the final obstacle, the
    straight walk penetrates the beam and the barrier pushes the penetrating frames out sideways (a 9 m/s jump through
    the beam instead of a duck: a local minimum); continuation keeps the solution on the ducking branch."""
    delta = None; logs = []
    # phase 1: root horizontal translation held at the straight walk's (the solver can only crouch / lean / step
    # differently, which selects the ducking branch); phase 2: the full problem from that warm start
    for bx in boxes_seq:
        M, log, delta = forward_solve(geom, q0, bx, iters=iters, delta0=delta, return_delta=True, freeze=(0, 1), **kw)
        logs.append(log)
    M, log, delta = forward_solve(geom, q0, boxes_seq[-1], iters=3 * iters, delta0=delta, return_delta=True, **kw)
    logs.append(log)
    return M, dict(stages=len(boxes_seq) + 1, last=logs[-1], phase1=logs[-2], first=logs[0])


def forward_solve(geom, q0, boxes, *, Q, tau_a, rho, margin=0.05, gamma=1e4, kappa=1e3, iters=300, floor=PHYS_FLOOR,
                  verbose=False, delta0=None, return_delta=False, freeze=()):
    """Forward problem of Formulation 2: M = argmin J0(q) + int Phi(q; boxes) dt + barrier, stance contacts fixed."""
    feat = Features(geom)
    T = len(q0)
    R_ = tau_a ** 2 * Q
    q0t = torch.as_tensor(q0, dtype=torch.float32)
    with torch.no_grad():
        p0 = feat.points(feat(q0t))
        v0 = (p0[2:] - p0[:-2]) / (2 * DT)
        st = torch.as_tensor(stance(geom, q0, floor), dtype=torch.float32)
        c0 = sole_corners(geom, q0t)
    c, Rb, h = boxes_tensors(boxes)
    floor = min(floor, float(c0[..., 2].min()) - 0.002)          # never above the walk's own lowest sole corner
    lo = torch.as_tensor(geom.model.jnt_range[1:, 0], dtype=torch.float32)
    hi = torch.as_tensor(geom.model.jnt_range[1:, 1], dtype=torch.float32)
    delta = (torch.zeros(T, 35) if delta0 is None else delta0.detach().clone()).requires_grad_(True)
    fmask = torch.ones(35)
    fmask[list(freeze)] = 0.                                     # frozen generalized coordinates (all frames)
    opt = torch.optim.LBFGS([delta], lr=1, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-9,
                            tolerance_change=1e-12, history_size=50)
    log = {}

    def closure():
        opt.zero_grad()
        q = qpos_of(q0t, delta * fmask)
        w = feat.world(q)
        p = feat.points(feat(q))
        v = (p[2:] - p[:-2]) / (2 * DT)
        j0 = 0.5 * DT * (Q * ((p - p0) ** 2).sum() + R_ * ((v - v0) ** 2).sum())
        # frames plus 3 interpolated sub-frames between consecutive frames (no tunnelling through thin boxes)
        a = torch.tensor([0.25, 0.5, 0.75])[:, None, None]
        qa, qb = q[:-1][None], q[1:][None]
        quat_b = torch.where(((qa[..., 3:7] * qb[..., 3:7]).sum(-1, keepdim=True) < 0), -qb[..., 3:7], qb[..., 3:7])
        quat = (1 - a) * qa[..., 3:7] + a * quat_b
        sub = torch.cat([(1 - a) * qa[..., :3] + a * qb[..., :3], quat / quat.norm(dim=-1, keepdim=True),
                         (1 - a) * qa[..., 7:] + a * qb[..., 7:]], -1).reshape(-1, 36)
        ws = feat.world(torch.cat([q, sub], 0))
        ps = PairSet(geom, ws, None)
        rows = ps.rows(c, h.norm(dim=-1), rho + 0.1)
        s, b, meta, _ = ps.clear(rows, c, Rb, h)
        fr = torch.cat([ps.k[kind]["f"][pp] for kind, pp in meta]) if len(s) else torch.zeros(0, dtype=torch.long)
        main = fr < T
        pot = DT * phi(s[main], rho).sum()
        bar = gamma * ((margin + 0.005 - s).clamp_min(0) ** 2).sum()
        cc = sole_corners(geom, q)
        con = kappa * ((((cc - c0) ** 2).sum(-1).sum(-1)) * st).sum()
        jl = 1e3 * (((q[:, 7:] - hi).clamp_min(0) ** 2).sum() + ((lo - q[:, 7:]).clamp_min(0) ** 2).sum())
        fl = kappa * ((floor - cc[..., 2]).clamp_min(0) ** 2).sum()             # soles never below the floor
        L = j0 + pot + bar + con + jl + fl
        L.backward()
        log.update(j0=float(j0), pot=float(pot), bar=float(bar), con=float(con), jl=float(jl), floor=float(fl), smin=float(s.min()) if len(s) else 9.)
        return L

    opt.step(closure)
    with torch.no_grad():
        delta = delta * fmask
        M = qpos_of(q0t, delta).numpy().astype(np.float64)
    return (M, log, delta.detach()) if return_delta else (M, log)


def beam(x=2.5, z_bottom=1.05, thick=0.10, depth=0.30, span=1.6, post=0.06):
    """2-post bridge across the corridor (slab along y at x), posts at its ends."""
    slab = dict(center=[x, 0., z_bottom + thick / 2], half=[depth / 2, span, thick / 2], yaw=0., role="main", kind="bridge",
                structure=0, support=False)
    posts = [dict(center=[x, sg * (span - post), z_bottom / 2], half=[post, post, z_bottom / 2], yaw=0., role="support",
                  kind="post", structure=0, support=True) for sg in (1., -1.)]
    return [slab] + posts


def pillar(x=2.5, y=0., half=0.15, height=1.5):
    return [dict(center=[x, y, height / 2], half=[half, half, height / 2], yaw=0., role="main", kind="grounded",
                 structure=0, support=False)]
