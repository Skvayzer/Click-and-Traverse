"""Spec G: Stage 1 of Variant 1 (Neon idea §5.1, §1.3; review Fix 1.3).

1. 10 cm grid; V_delta = Swept(Q0) \\ (Swept(M) (+) B_m): voxel cubes certainly intersected by a significant
   counterfactual's relaxed part at its masked frames (centre within h/2 of the part), minus cubes closer than m to M's
   swept body (exact cube-primitive separations for cubes whose centre lies within m + h*sqrt(3)/2 of M).
2. Voxel basis potentials: voxel v is a 10 cm box; Phi(q; w) = sum_v w_v Phi_v(q), Phi_v(q) = dt sum_{(t,s)} alpha_s
   phi(s_{s,v}(q_t)) (Phi is linear in w).
3. Convex problem in w >= 0 (solved to optimality with L-BFGS-B; the projected-gradient norm is reported):
      sum_{q in Q_sig} w_q softplus(beta [a_q . w + Delta_q])                     (review Fix-4 MaxEnt form)
        a_q[v] = Phi_v(M) - Phi_v(q) on q's mask pairs,  Delta_q = J0(M) - J0(q)
    + eta * sum_t (r0_t + G_t w)^T A_t (r0_t + G_t w) / sum_t r0_t^T A_t r0_t        (KKT least squares, Formulation 2)
        G_t[:, v] = grad_q Phi_v(M_t)  (all of M's primitives, optimisation frames)
    + lambda1 * |w|_1
4. Active voxels w_v > 0.05 max w; 26-connected components; the <= 3 heaviest are the initial boxes (oriented with the
   p̄* tangent at the component); each is tried with every support topology in Stage 2.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.ndimage import label
from scipy.optimize import minimize

from .geom import box_box_sat as box_box_separation, capsule_signed, dphi, phi, sphere_signed
from .grid import BodySDF, Grid, make_grid

H1 = 0.10
SQ3 = math.sqrt(3.)


def cube_clearance_to_body(geom, world, frames, centers, h, chunk=256):
    """[V] exact min separation between axis-aligned cubes (half h/2) at `centers` and the body primitives at frames."""
    c = geom.compiled; idx = c["indices"]
    fr = torch.as_tensor(frames)
    sph_c = world["centers"][fr][:, idx["sphere"]].reshape(-1, 3); sph_r = c["radii"][idx["sphere"]].float().repeat(len(fr))
    e = world["endpoints"][fr][:, idx["capsule"]]
    e0, e1 = e[:, :, 0].reshape(-1, 3), e[:, :, 1].reshape(-1, 3); cr = c["radii"][idx["capsule"]].float().repeat(len(fr))
    bc = world["centers"][fr][:, idx["box"]].reshape(-1, 3); bR = world["rotations"][fr][:, idx["box"]].reshape(-1, 3, 3)
    bh = c["half_sizes"][idx["box"]].float().repeat(len(fr), 1)
    I = torch.eye(3); hh = torch.full((3,), h / 2)
    C = torch.as_tensor(centers, dtype=torch.float32)
    out = []
    for a in range(0, len(C), chunk):
        v = C[a:a + chunk]
        d = [sphere_signed(sph_c[None], sph_r[None], v[:, None], I, hh).amin(1),
             capsule_signed(e0[None], e1[None], cr[None], v[:, None], I, hh).amin(1)]
        n, m = len(v), len(bc)
        d.append(box_box_separation(bc[None].expand(n, m, 3), bR[None].expand(n, m, 3, 3), bh[None].expand(n, m, 3),
                                    v[:, None].expand(n, m, 3), I.expand(n, m, 3, 3), hh.expand(n, m, 3)).amin(1))
        out.append(torch.stack(d, 0).amin(0))
    return torch.cat(out).numpy()


def v_delta(geom, sw, M, Qsig, *, margin, wM=None, h=H1, frames_M=None):
    """Grid, V_delta voxel indices, their exact cube clearance to M, and per-q swept sets."""
    wM = sw.world(M) if wM is None else wM
    worlds = {q["name"]: sw.world(q["q"]) for q in Qsig}
    lo = np.minimum.reduce([wM["centers"].amin((0, 1)).numpy()] + [w["centers"].amin((0, 1)).numpy() for w in worlds.values()])
    hi = np.maximum.reduce([wM["centers"].amax((0, 1)).numpy()] + [w["centers"].amax((0, 1)).numpy() for w in worlds.values()])
    grid = make_grid(lo, hi, h, pad=0.45)
    swept = np.zeros(grid.n, bool); per_q = {}
    for q in Qsig:
        occ = sw.occupancy(grid, worlds[q["name"]], mask=q["mask"], within=h / 2)
        per_q[q["name"]] = occ; swept |= occ
    cand = np.where(swept)[0]
    if not len(cand):
        return grid, cand, np.zeros(0), per_q
    fr = np.arange(len(M)) if frames_M is None else frames_M
    dc = BodySDF(geom, wM, fr)(grid.center_of(cand))
    keep = dc >= margin + h * SQ3 / 2
    shell = (dc >= margin) & ~keep               # centre test inconclusive: exact cube separation
    clr = np.where(keep, dc - h * SQ3 / 2, -1.)
    if shell.any():
        ex = cube_clearance_to_body(geom, wM, fr, grid.center_of(cand[shell]), h)
        clr[shell] = ex
        keep = keep | (shell & (np.where(shell, clr, -1) >= margin))
    keep &= grid.center_of(cand)[:, 2] - h / 2 >= -1e-6
    return grid, cand[keep], clr[keep], per_q


# ---------------------------------------------------------------------------------------------- basis potentials
def _rows(geom, world, mask_frames, mask, vox, h, reach_cut):
    """Candidate (pair, voxel) rows within reach_cut + primitive reach + h sqrt3/2. Returns per-kind dicts with
    features (as leaf tensors when grad is wanted) and row indices."""
    c = geom.compiled; idx = c["indices"]
    out = {}
    V = torch.as_tensor(vox, dtype=torch.float32)
    loc = c["local_endpoints"]
    for kind in ("sphere", "capsule", "box"):
        ids = idx[kind]
        if not len(ids):
            continue
        sel = torch.zeros(geom.n_shapes, dtype=torch.bool); sel[ids] = True
        m = torch.as_tensor(mask)[torch.as_tensor(mask_frames)] & sel[None]
        f_loc, s = torch.nonzero(m, as_tuple=True)
        if not len(f_loc):
            continue
        f = torch.as_tensor(mask_frames)[f_loc]
        cen = world["centers"][f, s]
        if kind == "sphere":
            reach = c["radii"][s].float()
        elif kind == "capsule":
            reach = (loc[s, 1] - loc[s, 0]).norm(dim=-1).float() / 2 + c["radii"][s].float()
        else:
            reach = c["half_sizes"][s].float().norm(dim=-1)
        rows_p, rows_v = [], []
        for a in range(0, len(cen), 2048):
            d = torch.cdist(cen[a:a + 2048], V)
            ok = d <= (reach[a:a + 2048, None] + reach_cut + h * SQ3 / 2)
            p, v = torch.nonzero(ok, as_tuple=True)
            rows_p.append(p + a); rows_v.append(v)
        out[kind] = dict(f=f, f_loc=f_loc, s=s, p=torch.cat(rows_p), v=torch.cat(rows_v))
    return out


def _clear_rows(geom, world, kind, d, vox, h, need_grad=False):
    """Clearance per row (pair d['p'][r], voxel d['v'][r]); with need_grad the primitive features are leaf copies."""
    c = geom.compiled
    f, s = d["f"][d["p"]], d["s"][d["p"]]
    V = torch.as_tensor(vox, dtype=torch.float32)[d["v"]]
    I = torch.eye(3).expand(len(f), 3, 3); hh = torch.full((len(f), 3), h / 2)
    leaves = []
    if kind == "sphere":
        p = world["centers"][f, s].detach().clone().requires_grad_(need_grad); leaves = [p]
        val = sphere_signed(p, c["radii"][s].float(), V, I, hh)
    elif kind == "capsule":
        e0 = world["endpoints"][f, s, 0].detach().clone().requires_grad_(need_grad)
        e1 = world["endpoints"][f, s, 1].detach().clone().requires_grad_(need_grad); leaves = [e0, e1]
        val = capsule_signed(e0, e1, c["radii"][s].float(), V, I, hh)
    else:
        bc = world["centers"][f, s].detach().clone().requires_grad_(need_grad)
        bR = world["rotations"][f, s].detach().clone().requires_grad_(need_grad); leaves = [bc, bR]
        val = box_box_separation(bc, bR, c["half_sizes"][s].float(), V, I, hh)
    return val, leaves


def basis_phi(geom, world, frames, mask, vox, h, rho, dt):
    """[V] Phi_v summed over the (frame in frames, primitive in mask) pairs."""
    rows = _rows(geom, world, frames, mask, vox, h, rho)
    out = torch.zeros(len(vox))
    for kind, d in rows.items():
        if not len(d["p"]):
            continue
        val, _ = _clear_rows(geom, world, kind, d, vox, h)
        out.index_add_(0, d["v"], phi(val, rho) * dt)
    return out.numpy()


def basis_force(geom, feat_slots, F, world, frames, vox, h, rho, dt):
    """G [n_frames, 35, V]: grad_q Phi_v(M_t) at the optimisation frames (all primitives)."""
    T = len(frames)
    mask = np.ones((world["centers"].shape[0], geom.n_shapes), bool)
    rows = _rows(geom, world, frames, mask, vox, h, rho)
    Gt = torch.zeros(T * len(vox), 35)                                           # [(t, v), 35]
    for kind, d in rows.items():
        if not len(d["p"]):
            continue
        val, leaves = _clear_rows(geom, world, kind, d, vox, h, need_grad=True)
        tot = phi(val, rho).sum()
        grads = torch.autograd.grad(tot, leaves)
        s = d["s"][d["p"]]; fl = d["f_loc"][d["p"]]
        gf = torch.cat([g.reshape(len(val), -1) for g in grads], 1)              # [N, nslot]
        slots = feat_slots(kind, s)                                               # [N, nslot] feature indices
        Fs = F[fl[:, None], slots]                                                # [N, nslot, 35]
        gq = torch.einsum("nk,nki->ni", gf, Fs)                                   # per-row generalized force
        Gt.index_add_(0, fl * len(vox) + d["v"], gq)
    return Gt.reshape(T, len(vox), 35).permute(0, 2, 1).contiguous()


def feature_slots(feat):
    """kind, shape ids [N] -> [N, nslot] indices into the 270 pose features of kkt.Features."""
    ns, nc, nb = len(feat.sph), len(feat.cap), len(feat.box)
    pos = {"sphere": {int(s): i for i, s in enumerate(feat.sph)}, "capsule": {int(s): i for i, s in enumerate(feat.cap)},
           "box": {int(s): i for i, s in enumerate(feat.box)}}

    def slots(kind, s):
        j = torch.tensor([pos[kind][int(x)] for x in s.tolist()])
        if kind == "sphere":
            return 3 * j[:, None] + torch.arange(3)
        if kind == "capsule":
            return 3 * ns + 6 * j[:, None] + torch.arange(6)
        a = 3 * ns + 6 * nc + 3 * j[:, None] + torch.arange(3)
        b = 3 * ns + 6 * nc + 3 * nb + 9 * j[:, None] + torch.arange(9)
        return torch.cat([a, b], 1)
    return slots


# ---------------------------------------------------------------------------------------------- convex problem
def solve(a, delta, wq, H, b, c0, *, beta, eta, lam1, maxiter=5000):
    """min_{w >= 0} sum_q wq softplus(beta (a_q.w + delta_q)) + eta (w^T H w + 2 b.w + c0) / c0 + lam1 sum w."""
    a = np.asarray(a, np.float64); delta = np.asarray(delta, np.float64); wq = np.asarray(wq, np.float64)
    H = np.asarray(H, np.float64); b = np.asarray(b, np.float64)
    n = a.shape[1]
    scale = eta / max(c0, 1e-12)

    def f(w):
        z = beta * (a @ w + delta)
        sp = np.logaddexp(0, z)
        sig = 0.5 * (1 + np.tanh(z / 2))
        Hw = H @ w
        val = (wq * sp).sum() + scale * (w @ Hw + 2 * b @ w + c0) + lam1 * w.sum()
        g = beta * (a.T @ (wq * sig)) + scale * (2 * Hw + 2 * b) + lam1
        return val, g

    res = minimize(f, np.zeros(n), jac=True, method="L-BFGS-B", bounds=[(0, None)] * n,
                   options=dict(maxiter=maxiter, ftol=1e-14, gtol=1e-10, maxcor=30))
    w = res.x
    _, g = f(w)
    pg = np.where(w > 0, g, np.minimum(g, 0))                   # projected gradient (KKT optimality of the bound problem)
    return w, dict(fun=float(res.fun), nit=int(res.nit), success=bool(res.success), proj_grad=float(np.abs(pg).max()),
                   message=str(res.message))


def components(grid, vox, w, rel=0.05, max_k=3):
    """26-connected components of the active voxels (w > rel max w), heaviest first (<= max_k)."""
    if not len(w) or w.max() <= 0:
        return []
    act = w > rel * w.max()
    occ = np.zeros(grid.shape, bool)
    ijk = np.stack(np.unravel_index(vox[act], grid.shape), -1)
    occ[tuple(ijk.T)] = True
    lab, n = label(occ, structure=np.ones((3, 3, 3)))
    wmap = np.zeros(grid.shape); wmap[tuple(np.stack(np.unravel_index(vox, grid.shape), -1).T)] = w
    comps = []
    for k in range(1, n + 1):
        sel = np.argwhere(lab == k)
        flat = np.ravel_multi_index(tuple(sel.T), grid.shape)
        comps.append(dict(voxels=flat, weight=float(wmap[tuple(sel.T)].sum()), centers=grid.center_of(flat)))
    comps.sort(key=lambda c: -c["weight"])
    return comps[:max_k]
