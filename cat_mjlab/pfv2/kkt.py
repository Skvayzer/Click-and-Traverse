"""Spec E: effort J0, Jacobians, stance contacts and the inverse-KKT residual (Neon idea §1.2 Formulation 2; review Fix 5).

J0 is the body-space form Neon allows ("or equivalently body-space J0 pulled back via J_s(q)"), which needs no mixing of
metres and radians:
    J0(q) = 1/2 int ( Q sum_p |p(q_t) - p(q0_t)|^2 + R sum_p |p'(q_t) - p'(q0_t)|^2 ) dt,   R = tau_a^2 Q,
over the body points p = the 2 hand-sphere centres, 11 proxy-box centres and the 44 capsule end points (57 points), with
q0 = D* (the D_geo phase that matches M's legs). Its Euler-Lagrange term at q_M is exactly (the J' terms cancel)
    dJ0/dq = sum_p J_p^T [ Q (p_M - p_0) - R (p_M'' - p_0'') ],
with p'' from a Savitzky-Golay second derivative. The KKT residual (Formulation 2) at frame t is
    r_t(theta, lambda) = dJ0/dq + grad_q Phi(q_M(t); theta) + J_c^T lambda_c,
in the 35 generalized velocity coordinates delta of q (root translation, root rotation vector in the world frame,
29 hinges). grad_q Phi = F_t^T grad_f Phi where f are the primitive pose features (sphere centres, capsule end points,
box centres and rotation matrices) and F_t = df/d delta (forward-mode AD through TorchFK).
The inner min over lambda_c in the W^-1 norm is the closed-form projection
    min_lambda |r + J_c^T lambda|^2_{W^-1} = r^T A_t r,   A_t = W^-1 - W^-1 J_c^T (J_c W^-1 J_c^T)^+ J_c W^-1,
with W_t = sum_p J_p^T J_p + eps I (the body-space kinematic metric) and J_c the Jacobian of the 4 sole-box bottom corners
of each stance foot (stance = lowest foot point within 2.5 cm of the window floor and foot speed < 0.25 m/s).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.signal import savgol_filter

from ..collision import transform_primitives

NV = 35
SG_WIN, SG_ORD = 15, 3                    # Savitzky-Golay smoothing of p'' (0.3 s at 50 Hz, cubic)
STANCE_DZ, STANCE_V = 0.025, 0.25


def quat_mul_t(a, b):
    aw, ax, ay, az = a.unbind(-1); bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_exp_t(w):
    th = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
    small = th < 1e-8
    k = torch.where(small, 0.5 - th ** 2 / 48, torch.sin(th / 2) / torch.where(small, torch.ones_like(th), th))
    return torch.cat([torch.cos(th / 2), k * w], -1)


def qpos_of(q0, delta):
    """q0 [..., 36] (+) delta [..., 35]: root translation, world-frame rotation vector, hinges."""
    return torch.cat([q0[..., :3] + delta[..., :3], quat_mul_t(quat_exp_t(delta[..., 3:6]), q0[..., 3:7]),
                      q0[..., 7:] + delta[..., 6:]], -1)


class Features:
    """Primitive pose features f(q) [T, 270] = sphere centres (2 x 3), capsule end points (22 x 2 x 3), box centres
    (11 x 3), box rotation matrices (11 x 9), and the 57 J0 body points (first 171 entries)."""

    def __init__(self, geom):
        self.g = geom
        idx = geom.compiled["indices"]
        self.sph, self.cap, self.box = idx["sphere"], idx["capsule"], idx["box"]
        self.n_pts = len(self.sph) + 2 * len(self.cap) + len(self.box)
        self.n = 3 * self.n_pts + 9 * len(self.box)

    def world(self, qpos):
        xpos, xmat = self.g.fk(qpos)
        return transform_primitives(xpos, xmat, self.g.compiled)

    def __call__(self, qpos):
        w = self.world(qpos)
        T = qpos.shape[0]
        parts = [w["centers"][:, self.sph].reshape(T, -1), w["endpoints"][:, self.cap].reshape(T, -1),
                 w["centers"][:, self.box].reshape(T, -1), w["rotations"][:, self.box].reshape(T, -1)]
        return torch.cat(parts, -1)

    def split(self, f):
        """f [..., 270] -> dict(sphere [.., ns, 3], cap [.., nc, 2, 3], box_c [.., nb, 3], box_R [.., nb, 3, 3])."""
        ns, nc, nb = len(self.sph), len(self.cap), len(self.box)
        a = 3 * ns; b = a + 6 * nc; c = b + 3 * nb
        sh = f.shape[:-1]
        return dict(sphere=f[..., :a].reshape(*sh, ns, 3), cap=f[..., a:b].reshape(*sh, nc, 2, 3),
                    box_c=f[..., b:c].reshape(*sh, nb, 3), box_R=f[..., c:].reshape(*sh, nb, 3, 3))

    def points(self, f):
        return f[..., :3 * self.n_pts].reshape(*f.shape[:-1], self.n_pts, 3)

    def jacobian(self, qpos):
        """F [T, 270, 35] = d f / d delta at qpos [T, 36] (forward-mode AD, one jvp per generalized coordinate)."""
        q0 = torch.as_tensor(qpos, dtype=torch.float32)
        T = q0.shape[0]
        cols = []
        for i in range(NV):
            e = torch.zeros(T, NV); e[:, i] = 1.
            _, jv = torch.func.jvp(lambda d: self(qpos_of(q0, d)), (torch.zeros(T, NV),), (e,))
            cols.append(jv)
        return torch.stack(cols, -1)


def sg_d2(x, dt=0.02):
    n = len(x)
    w = min(SG_WIN, n if n % 2 == 1 else n - 1)
    return savgol_filter(x, w, SG_ORD, deriv=2, delta=dt, axis=0, mode="interp")


def sg_d1(x, dt=0.02):
    n = len(x)
    w = min(SG_WIN, n if n % 2 == 1 else n - 1)
    return savgol_filter(x, w, SG_ORD, deriv=1, delta=dt, axis=0, mode="interp")


def j0(feat, q, q0, Q, R, dt=0.02):
    """J0(q) relative to q0 (both [T, 36] numpy), body-space, trapezoid-free Riemann sum."""
    with torch.no_grad():
        p = feat.points(feat(torch.as_tensor(q, dtype=torch.float32))).numpy()
        p0 = feat.points(feat(torch.as_tensor(q0, dtype=torch.float32))).numpy()
    v, v0 = sg_d1(p, dt), sg_d1(p0, dt)
    return float(0.5 * dt * (Q * ((p - p0) ** 2).sum() + R * ((v - v0) ** 2).sum()))


def stance(geom, M, floor, dt=0.02):
    """[T, 2] stance flags per foot."""
    from ..cos.features import _extent
    w, xpos = geom.primitives(torch.as_tensor(M, dtype=torch.float32))
    lo = _extent(w, geom.compiled)[0].numpy()
    fz = np.stack([lo[:, [5, 6, 7], 2].min(1), lo[:, [12, 13, 14], 2].min(1)], 1)
    fxy = xpos[:, geom.feet_bodies, :2].numpy()
    v = np.linalg.norm(np.gradient(fxy, dt, axis=0), axis=-1)
    return (fz - floor < STANCE_DZ) & (v < STANCE_V)


def sole_corners(geom, qpos):
    """[T, 2, 4, 3] bottom corners of the left / right sole boxes (proxy shapes 6, 13)."""
    xpos, xmat = geom.fk(qpos)
    w = transform_primitives(xpos, xmat, geom.compiled)
    out = []
    for s in (6, 13):
        c, R, h = w["centers"][:, s], w["rotations"][:, s], geom.compiled["half_sizes"][s].float()
        loc = torch.tensor([[sx * h[0], sy * h[1], -h[2]] for sx in (-1, 1) for sy in (-1, 1)])
        out.append(c[:, None] + torch.einsum("tij,kj->tki", R, loc))
    return torch.stack(out, 1)


def contact_jacobian(geom, M, st):
    """J_c [T, 24, 35] (rows of non-stance feet zeroed)."""
    q0 = torch.as_tensor(M, dtype=torch.float32)
    T = len(M)
    cols = []
    for i in range(NV):
        e = torch.zeros(T, NV); e[:, i] = 1.
        _, jv = torch.func.jvp(lambda d: sole_corners(geom, qpos_of(q0, d)).reshape(T, -1), (torch.zeros(T, NV),), (e,))
        cols.append(jv)
    J = torch.stack(cols, -1).reshape(T, 2, 12, NV)
    J = J * torch.as_tensor(st, dtype=torch.float32)[:, :, None, None]
    return J.reshape(T, 24, NV)


class KKT:
    """Everything of Formulation 2 that does not depend on theta, for one window at frames `frames` (25 Hz)."""

    def __init__(self, geom, feat, M, q0, *, Q, tau_a, floor, frames, eps=1e-4, dt=0.02):
        self.Q, self.R = Q, tau_a ** 2 * Q
        self.frames = np.asarray(frames)
        Mt = torch.as_tensor(M, dtype=torch.float32)
        with torch.no_grad():
            fM = feat(Mt); f0 = feat(torch.as_tensor(q0, dtype=torch.float32))
        pM, p0 = feat.points(fM).numpy(), feat.points(f0).numpy()
        aM, a0 = sg_d2(pM, dt), sg_d2(p0, dt)
        F = feat.jacobian(M[self.frames])                                   # [n, 270, 35]
        self.F = F
        Jp = F[:, :3 * feat.n_pts]                                          # [n, 171, 35]
        v = torch.as_tensor(self.Q * (pM - p0) - self.R * (aM - a0), dtype=torch.float32)[self.frames].reshape(len(self.frames), -1)
        self.r0 = torch.einsum("tki,tk->ti", Jp, v)                         # dJ0/dq at M, [n, 35]
        W = torch.einsum("tki,tkj->tij", Jp, Jp) + eps * torch.eye(NV)
        st = stance(geom, M, floor, dt)
        self.stance = st
        Jc = contact_jacobian(geom, M[self.frames], st[self.frames])
        Wi = torch.linalg.inv(W)
        G = Jc @ Wi @ Jc.transpose(1, 2)
        self.A = Wi - Wi @ Jc.transpose(1, 2) @ torch.linalg.pinv(G, hermitian=True) @ Jc @ Wi     # [n, 35, 35]
        self.A = 0.5 * (self.A + self.A.transpose(1, 2))
        self.fM = fM[self.frames]
        self.feat = feat

    def force(self, gradf):
        """grad_q Phi [n, 35] from grad_f Phi [n, 270]."""
        return torch.einsum("tki,tk->ti", self.F, gradf)

    def residual_sq(self, gq, alpha=1.):
        """sum_t (r0 + alpha g)^T A (r0 + alpha g) for g = grad_q Phi [n, 35]."""
        r = self.r0 + alpha * gq
        return torch.einsum("ti,tij,tj->", r, self.A, r)

    def r2(self, gq, frames_mask=None):
        """R^2_KKT with the optimal alpha >= 0 (review Fix 5.2) over frames_mask [n] (default all)."""
        m = torch.ones(len(self.frames), dtype=torch.bool) if frames_mask is None else torch.as_tensor(frames_mask)
        r0, g, A = self.r0[m], gq[m], self.A[m]
        a_rr = torch.einsum("ti,tij,tj->", r0, A, r0); a_rg = torch.einsum("ti,tij,tj->", r0, A, g)
        a_gg = torch.einsum("ti,tij,tj->", g, A, g)
        alpha = torch.clamp(-a_rg / a_gg.clamp_min(1e-12), min=0.)
        res = a_rr + 2 * alpha * a_rg + alpha ** 2 * a_gg
        return float(1 - res / a_rr.clamp_min(1e-12)), float(alpha)
