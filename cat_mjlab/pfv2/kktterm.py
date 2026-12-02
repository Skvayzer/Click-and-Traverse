"""Spec E wired into G / H / J: the Formulation-2 KKT residual as a function of the boxes (Neon idea §1.2 F2).

    r_t(theta) = r0_t + sum_s J_s(M_t)^T grad_{p_s} Phi(p_s(M_t); theta),   r0_t = dJ0/dq at M_t   (kkt.KKT)
    residual(theta) = sum_t r_t^T A_t r_t / sum_t r0_t^T A_t r0_t,
A_t = the stance-contact projection of kkt.KKT (closed-form lambda: W^-1 - W^-1 J_c^T (J_c W^-1 J_c^T)^+ J_c W^-1), at the
optimisation frames (25 Hz), all of M's primitives. grad_{p_s} Phi is taken on per-row leaf copies of the primitive poses
(PairSet.clear(leaf=True)) and mapped to generalized forces by the feature Jacobian F (TorchFK); with create_graph it is
differentiable in the box parameters (Stage 2's small eta_kkt term). Phi here has no dt factor: the Euler-Lagrange
equation holds per time t.
Stage 1 uses the same residual through the voxel basis (stage1.basis_force): H = sum_t G_t^T A_t G_t, b = sum_t G_t^T A_t r0_t.
R2_KKT (spec J) = 1 - residual(alpha* theta) with the optimal alpha >= 0 (kkt.KKT.r2).
"""
from __future__ import annotations

import torch

from .geom import phi
from .pairs import PairSet
from .stage1 import feature_slots


class KKTTerm:
    def __init__(self, geom, feat, kkt, wM):
        self.kkt = kkt
        self.ps = PairSet(geom, wM, None, kkt.frames)
        self.slots = feature_slots(feat)
        T = wM["centers"].shape[0]
        self.floc = torch.full((T,), -1, dtype=torch.long)
        self.floc[torch.as_tensor(kkt.frames)] = torch.arange(len(kkt.frames))
        self.n = len(kkt.frames)
        with torch.no_grad():
            self.c0 = float(kkt.residual_sq(torch.zeros_like(kkt.r0)))

    def gq(self, c, R, h, w, scene, B, rho, cut, create_graph=False):
        """grad_q Phi(M_t; scene) [B, n, 35] for box tensors c, R, h [N_box, ...], weights w, scene index [N_box]."""
        out = torch.zeros(B * self.n, 35)
        if not len(c):
            return out.reshape(B, self.n, 35)
        rows = self.ps.rows(c, h.norm(dim=-1), cut)
        with torch.enable_grad():                      # the force is a gradient even when called under no_grad
            s, b, meta, leaves = self.ps.clear(rows, c, R, h, leaf=True)
            if not len(s):
                return out.reshape(B, self.n, 35)
            tot = (w[b] * phi(s, rho)).sum()
            xs = [x for _, _, xx in leaves for x in xx]
            grads = torch.autograd.grad(tot, xs, create_graph=create_graph, allow_unused=True)
        if not create_graph:
            grads = [None if g is None else g.detach() for g in grads]
        gi = 0; off = 0
        for (kind, p, xx) in leaves:
            n_rows = len(p)
            gs = []
            for x in xx:
                g = grads[gi]; gi += 1
                gs.append(torch.zeros_like(x) if g is None else g)
            gf = torch.cat([g.reshape(n_rows, -1) for g in gs], 1)                      # [N, nslot]
            d = self.ps.k[kind]
            f, sh = d["f"][p], d["s"][p]
            fl = self.floc[f]
            Fs = self.kkt.F[fl[:, None], self.slots(kind, sh)]                           # [N, nslot, 35]
            gq = torch.einsum("nk,nki->ni", gf, Fs)
            bb = b[off:off + n_rows]; off += n_rows
            out = out.index_add(0, scene[bb] * self.n + fl, gq)
        return out.reshape(B, self.n, 35)

    def residual(self, gq):
        """[B] normalised residual for gq [B, n, 35]."""
        r = self.kkt.r0[None] + gq
        return torch.einsum("bti,tij,btj->b", r, self.kkt.A, r) / max(self.c0, 1e-12)

    def r2_boxes(self, boxes, rho):
        """(R2_KKT, alpha*) of a fixed box list (main boxes, weight 1)."""
        from .explain import boxes_t
        if not boxes:
            return 0., 0.
        c, R, h = boxes_t(boxes)
        g = self.gq(c, R, h, torch.ones(len(c)), torch.zeros(len(c), dtype=torch.long), 1, rho, rho + 0.25)[0].detach()
        return self.kkt.r2(g)

    def residual_boxes(self, boxes, rho):
        from .explain import boxes_t
        if not boxes:
            return 1.
        c, R, h = boxes_t(boxes)
        g = self.gq(c, R, h, torch.ones(len(c)), torch.zeros(len(c), dtype=torch.long), 1, rho, rho + 0.25).detach()
        return float(self.residual(g)[0])


def stage1_quadratic(kkt, G):
    """H [V, V], b [V], c0 of the Stage-1 KKT least squares from the voxel force basis G [n, 35, V] (float64 numpy)."""
    A = kkt.A.double(); G = G.double(); r0 = kkt.r0.double()
    AG = torch.einsum("tij,tjv->tiv", A, G)
    H = torch.einsum("tiv,tiu->vu", G, AG)
    b = torch.einsum("tiv,ti->v", AG, r0)
    c0 = torch.einsum("ti,tij,tj->", r0, A, r0)
    return H.numpy(), b.numpy(), float(c0)
