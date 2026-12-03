"""Spec H (Variant 1 Stage 2) and the scene post-processing shared with spec I.

Scene = up to K_MAX structures; structure k = one universal gravity-supported primitive (review Fix 4.1, zero family
labels) with yaw psi_k, an on/off weight w_k = sigmoid(l_k / tau) sharpened to {0, 1} (Neon §1.3 "binarize/sharpen"):
  0 grounded block / wall    one box from the floor:       c = (x, y, zt/2), h = (hu, hv, zt/2)
  1 2-post bridge            slab (hu <= 0.20 m: slim depth along the path) on 2 posts at its transverse ends; the slab
                             bottom z0 may lift at most 15 cm above its Stage-1 initial height
  2 4-leg table              slab on 4 corner legs (the slab may extend outward so the legs clear M)
  3 wall-anchored cantilever slab fixed to a floor wall on one transverse side; wall length >= 1 m (or the slab
                             depth), cantilever aspect reach / wall length <= 0.8
Objective (Neon idea §1.3, §5.1; review Fix 4.2):
  L = sum_q w_q softplus(beta [Phi_mask(M) - Phi_mask(q) + Delta_q])                     (F; spec F)
    + eta_kkt * KKT residual / residual(theta = 0)                                          (spec E; enabled last)
    + gamma_D * mean_phases [delta - pen_{D_geo, all}]_+                                    (soft whole-body D margin)
    + lambda0 * K   (K = sum_k w_k, the number of structures; supports are paid through C_sup) (MDL)
    + lambda_phys * R_phys  (sin^2 2psi, height / aspect bounds; the 4 cm minimum thickness is hard in the
                             parametrisation: every half extent >= HMIN = 2.05 cm)
    + gamma * sum_{box pairs} [eps_o - sep]_+^2,  eps_o = 5 mm                              (overlap barrier, parent
                             2026-12-03: pairs of boxes of distinct structures, support-support pairs inside one
                             structure (legs, posts) and pairs of a structure box and a room wall, exact separating-axis
                             sep, unweighted like the clearance barrier; never between a slab and its own supports. The
                             room walls are drawn once per window before Stage 2.)
    + lambda_sup * C_sup    (support material: summed support-box volume / reference post 0.05 x 0.05 x 1 m;
                             interpretation approved by the parent 2026-12-03; lambda_sup = 2.5e-3 keeps the
                             pre-tuning weight of the unnormalised term, tuned on TRAIN with the other weights)
    + gamma * sum_{M pairs, boxes} [m_target + eps - s]_+^2,  eps = 5 mm                   (clearance barrier, not
                                                                                             weighted by w_k)
Optimiser: batched Adam over restarts, ~200 steps; rho-homotopy 0.60 -> 0.25 m (geometric); transverse parameters (v)
first: along-path parameters (u extent and offset) are frozen for the first 30 % of the steps.
Post-processing per scene: binarise w; COS room walls (synth.room_walls); corridor sealing (each structure's
corridor-crossing faces pushed outward toward the room walls while M stays >= m_target clear, nothing overlaps another
structure or a room wall, and a cantilever keeps reach / wall length <= 0.8); COS distractors (synth.distractors); exact
100 Hz synth.verify; minimal face-normal shrink of the offending box for violations < 1 cm (face = the one whose
outward normal is the box's separating direction at the closest point; supports follow a moved slab face;
re-verified); reject if any thickness < 4 cm or any two boxes of the scene overlap.
Bug fixes after the Neon code review (2026-12-03): supports are emitted with role "support"; the D margin uses only
valid non-support boxes and an off structure cannot block D (s_eff = s + (1 - w) * 2 m); MDL counts structures;
the 4 cm thickness is hard; shrink face from the closest point; seal keeps the cantilever aspect and the room walls.
Overlap barrier (parent decision after the fixes, 2026-12-03): the soft lambda_phys [-sep]_+^2 penalty between structures
is replaced by the hard-margin barrier above (support-support pairs of one structure included); finalize rejects a
scene only when an overlap is deeper than OVERLAP_TOL = 1 cm (parent, revised: COS has no overlap check and static MuJoCo
boxes do not collide with each other; 1 cm = the verify-shrink scale) and logs the scene's max overlap.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as Fn

from ..cos.synth import MARGIN, Body, distractors, room_walls, verify
from .geom import body_box_signed, phi, rotz_t
from .objective import nll_f3, nll_fix4
from .pairs import PairSet

K_MAX = 4
NB = 5                                         # max boxes per structure (table: slab + 4 legs)
TOPO = ("grounded", "bridge", "table", "cantilever")
NBOX = torch.tensor([1, 3, 5, 2])                # boxes per topology (reporting only; the MDL counts structures)
EPS = 0.005
HMIN = 0.0205                                  # hard minimum half extent of every box (4 cm thickness rule, + 0.5 mm)
OFF_SHIFT = 2.0                                # D margin: an off structure is moved (1 - w) * 2 m away from D
OVERLAP_TOL = 0.01                             # finalize: reject only overlaps deeper than 1 cm (parent, revised)
SUP_REF = 0.05 * 0.05 * 1.0                    # reference post volume (m^3): C_sup = support volume / SUP_REF (unitless)
HP2 = dict(beta=50., Q=0.01, tau_a=0.4, lam0=0.10, lam_phys=1e4, lam_sup=2.5e-3, gamma=1e4, gamma_D=10.0, delta=0.03,
           eta_kkt=0.1, rho0=0.60, rho1=0.25, steps=200, restarts=8, lr=0.01, lr_ang=0.02, lr_logit=0.1, u_freeze=0.3,
           tau0=1.0, tau1=0.05, m_lo=0.055, m_hi=0.14, cull=0.25, refresh=10, bridge_depth=0.20, z0_lift=0.15,
           wall_min=1.0, cant_aspect=0.8, z_top=2.10, slab_min=0.30, eps_o=0.005)


def _sp(x):
    return Fn.softplus(x)


def _isp(y):
    y = max(float(y), 1e-4)
    return math.log(math.expm1(y)) if y < 20 else y


def _sp_sharp(x, beta=100.):
    """Softplus with sharpness beta: = x up to < 1e-10 m for x >= 0.25 m, smooth and >= 0 everywhere."""
    return Fn.softplus(x, beta=beta)


class Scenes(torch.nn.Module):
    """Batch of B scenes x K_MAX structures. Raw parameters [B, K, 10]:
    0 a_u, 1 a_v (anchor offsets along the initial u / v axes), 2 dpsi, 3 hu, 4 hv (HMIN + softplus), 5 z0 (slab
    bottom, m; 2 HMIN + sharp softplus so that support heights stay >= 4 cm), 6 top (grounded: 2 HMIN + softplus top
    height; slab: HMIN + softplus half thickness), 7 su, 8 sv (support sizes, HMIN + softplus), 9 logit.
    Every half extent of every valid box is >= HMIN by construction (hard 4 cm thickness rule)."""

    def __init__(self, init):
        """init: list over B of lists of dict(topo, x, y, psi, hu, hv, z0, z1, side) (side: cantilever wall side +-1)."""
        super().__init__()
        B = len(init)
        P = torch.zeros(B, K_MAX, 10)
        self.register_buffer("valid", torch.zeros(B, K_MAX, dtype=torch.bool))
        self.register_buffer("topo", torch.zeros(B, K_MAX, dtype=torch.long))
        self.register_buffer("x0", torch.zeros(B, K_MAX)); self.register_buffer("y0", torch.zeros(B, K_MAX))
        self.register_buffer("psi0", torch.zeros(B, K_MAX)); self.register_buffer("z0i", torch.zeros(B, K_MAX))
        self.register_buffer("side", torch.ones(B, K_MAX))
        for b, scene in enumerate(init):
            for k, s in enumerate(scene[:K_MAX]):
                self.valid[b, k] = True; self.topo[b, k] = TOPO.index(s["topo"])
                self.x0[b, k], self.y0[b, k], self.psi0[b, k] = s["x"], s["y"], s["psi"]
                self.z0i[b, k] = s.get("z0", 0.); self.side[b, k] = s.get("side", 1.)
                # initial sizes as before the hard-thickness fix (hu + 1 mm, post / leg half 0.02 + su, wall tw + 1 mm)
                P[b, k, 3], P[b, k, 4] = _isp(s["hu"] + 1e-3 - HMIN), _isp(s["hv"] + 1e-3 - HMIN)
                P[b, k, 5] = s.get("z0", 0.)
                if s["topo"] == "grounded":
                    P[b, k, 6] = _isp(s["z1"] - 2 * HMIN)
                else:
                    P[b, k, 6] = _isp(max((s["z1"] - s["z0"]) / 2, 0.02) - HMIN)
                if s["topo"] == "cantilever":
                    P[b, k, 7] = _isp(s.get("tw", 0.05) + 1e-3 - HMIN)
                    P[b, k, 8] = _isp(max(s.get("Lw", s["hv"] / 0.8) - s["hu"], 0.05))
                else:
                    P[b, k, 7] = _isp(0.02 + s.get("su", 0.03) - HMIN)
                    P[b, k, 8] = _isp(0.02 + s.get("sv", 0.03) - HMIN)
                P[b, k, 9] = 3.0
        self.p = torch.nn.Parameter(P)
        self.B = B

    def groups(self):
        """Parameter index sets for the optimiser schedule."""
        return dict(u=[0, 3], v=[1, 4], ang=[2], z=[5, 6], sup=[7, 8], logit=[9])

    def struct(self):
        p = self.p
        psi = self.psi0 + p[..., 2]
        c0, s0 = torch.cos(self.psi0), torch.sin(self.psi0)
        x = self.x0 + p[..., 0] * c0 - p[..., 1] * s0
        y = self.y0 + p[..., 0] * s0 + p[..., 1] * c0
        hu, hv = HMIN + _sp(p[..., 3]), HMIN + _sp(p[..., 4])
        grounded = self.topo == 0
        z0 = torch.where(grounded, torch.zeros_like(p[..., 5]), 2 * HMIN + _sp_sharp(p[..., 5] - 2 * HMIN))
        z1 = torch.where(grounded, 2 * HMIN + _sp(p[..., 6]), z0 + 2 * (HMIN + _sp(p[..., 6])))
        return dict(x=x, y=y, psi=psi, hu=hu, hv=hv, z0=z0, z1=z1)

    def boxes(self, tau=None):
        """Box tensors [B, K, NB]: c [.., 3], h [.., 3], psi, valid, w (structure weight), support flag."""
        st = self.struct(); p = self.p
        B, K = self.B, K_MAX
        x, y, psi, hu, hv, z0, z1 = (st[k] for k in ("x", "y", "psi", "hu", "hv", "z0", "z1"))
        cu, su_ = torch.cos(psi), torch.sin(psi)
        def at(du, dv):
            return x + du * cu - dv * su_, y + du * su_ + dv * cu
        c = torch.zeros(B, K, NB, 3); h = torch.zeros(B, K, NB, 3) + HMIN
        valid = torch.zeros(B, K, NB, dtype=torch.bool); sup = torch.zeros(B, K, NB, dtype=torch.bool)
        topo = self.topo
        # main element
        c[..., 0, 0], c[..., 0, 1], c[..., 0, 2] = x, y, 0.5 * (z0 + z1)
        h[..., 0, 0], h[..., 0, 1], h[..., 0, 2] = hu, hv, 0.5 * (z1 - z0)
        valid[..., 0] = self.valid
        # bridge posts at the transverse ends; every support half extent >= HMIN (posts / legs of a slab narrower
        # than 2 HMIN would touch each other: the overlap barrier on support-support pairs pushes the slab wider)
        s7, s8 = _sp(p[..., 7]), _sp(p[..., 8])
        pu = HMIN + torch.minimum(s7, hu - HMIN); pv = HMIN + torch.minimum(s8, (0.5 * hv - HMIN).clamp_min(0))
        lu = HMIN + torch.minimum(s7, (0.5 * hu - HMIN).clamp_min(0))
        lv = HMIN + torch.minimum(s8, (0.5 * hv - HMIN).clamp_min(0))
        tw = HMIN + s7; Lw = hu + s8
        isb, ist, isc = (topo == 1) & self.valid, (topo == 2) & self.valid, (topo == 3) & self.valid
        for j, sg in enumerate((1., -1.)):
            px, py = at(torch.zeros_like(hv), sg * (hv - pv))
            sel = isb
            c[..., 1 + j, 0] = torch.where(sel, px, c[..., 1 + j, 0]); c[..., 1 + j, 1] = torch.where(sel, py, c[..., 1 + j, 1])
            c[..., 1 + j, 2] = torch.where(sel, 0.5 * z0, c[..., 1 + j, 2])
            h[..., 1 + j, 0] = torch.where(sel, pu, h[..., 1 + j, 0]); h[..., 1 + j, 1] = torch.where(sel, pv, h[..., 1 + j, 1])
            h[..., 1 + j, 2] = torch.where(sel, 0.5 * z0, h[..., 1 + j, 2])
            valid[..., 1 + j] |= sel; sup[..., 1 + j] |= sel
        # table legs at the corners
        for j, (a, b_) in enumerate(((1., 1.), (1., -1.), (-1., 1.), (-1., -1.))):
            px, py = at(a * (hu - lu), b_ * (hv - lv))
            sel = ist
            c[..., 1 + j, 0] = torch.where(sel, px, c[..., 1 + j, 0]); c[..., 1 + j, 1] = torch.where(sel, py, c[..., 1 + j, 1])
            c[..., 1 + j, 2] = torch.where(sel, 0.5 * z0, c[..., 1 + j, 2])
            h[..., 1 + j, 0] = torch.where(sel, lu, h[..., 1 + j, 0]); h[..., 1 + j, 1] = torch.where(sel, lv, h[..., 1 + j, 1])
            h[..., 1 + j, 2] = torch.where(sel, 0.5 * z0, h[..., 1 + j, 2])
            valid[..., 1 + j] |= sel; sup[..., 1 + j] |= sel
        # cantilever wall on one transverse side, floor to slab top, length 2 Lw along u
        px, py = at(torch.zeros_like(hv), self.side * (hv + tw))
        sel = isc
        c[..., 1, 0] = torch.where(sel, px, c[..., 1, 0]); c[..., 1, 1] = torch.where(sel, py, c[..., 1, 1])
        c[..., 1, 2] = torch.where(sel, 0.5 * z1, c[..., 1, 2])
        h[..., 1, 0] = torch.where(sel, Lw, h[..., 1, 0]); h[..., 1, 1] = torch.where(sel, tw, h[..., 1, 1])
        h[..., 1, 2] = torch.where(sel, 0.5 * z1, h[..., 1, 2])
        valid[..., 1] |= sel; sup[..., 1] |= sel
        tau = 1.0 if tau is None else tau
        w = torch.sigmoid(p[..., 9] / tau) * self.valid
        psi_b = psi[..., None].expand(B, K, NB)
        return dict(c=c, h=h, psi=psi_b, valid=valid, sup=sup, w=w, st=st, tw=tw, Lw=Lw)


def r_phys(sc, bx, hp):
    """[B] physical-plausibility penalty."""
    st, valid, w = bx["st"], bx["valid"], bx["w"]
    topo = sc.topo
    v = valid.float()
    thick = ((0.02 - bx["h"]).clamp_min(0) ** 2).sum(-1)
    pen = (thick * v).sum((1, 2))
    pen = pen + ((torch.sin(2 * st["psi"]) ** 2) * sc.valid).sum(1)
    pen = pen + (((bx["h"] - 2.0).clamp_min(0) ** 2).sum(-1) * v).sum((1, 2))
    grounded = (topo == 0) & sc.valid; slab = (topo > 0) & sc.valid
    pen = pen + (((st["z1"] - hp["z_top"]).clamp_min(0) ** 2) * sc.valid).sum(1)
    pen = pen + (((hp["slab_min"] - st["z0"]).clamp_min(0) ** 2) * slab).sum(1)
    br = (topo == 1) & sc.valid
    pen = pen + (((st["hu"] - hp["bridge_depth"]).clamp_min(0) ** 2) * br).sum(1)
    pen = pen + (((st["z0"] - (sc.z0i + hp["z0_lift"])).clamp_min(0) ** 2) * br).sum(1)
    ca = (topo == 3) & sc.valid
    pen = pen + (((hp["wall_min"] - 2 * bx["Lw"]).clamp_min(0) ** 2) * ca).sum(1)
    pen = pen + (((2 * st["hv"] - hp["cant_aspect"] * 2 * bx["Lw"]).clamp_min(0) ** 2) * ca).sum(1)
    return pen


def overlap_barrier(bx, walls, eps_o):
    """[B] sum of max(0, eps_o - sep)^2 over pairs of valid boxes of distinct structures, support-support pairs inside
    one structure (legs, posts), and (valid structure box, room wall) pairs; sep = exact separating-axis value
    (geom.body_box_signed). Unweighted by w, like the clearance barrier. A slab and its own supports are never paired.
    walls: (c [W, 3], R [W, 3, 3], h [W, 3]) or None."""
    B, K, N = bx["valid"].shape
    KN = K * N
    c = bx["c"].reshape(B, KN, 3); h = bx["h"].reshape(B, KN, 3); R = rotz_t(bx["psi"].reshape(B, KN))
    val = bx["valid"].reshape(B, KN); sup = bx["sup"].reshape(B, KN)
    sid = torch.arange(K).repeat_interleave(N)
    i, j = torch.triu_indices(KN, KN, 1)
    pair = (sid[i] != sid[j])[None] | (sup[:, i] & sup[:, j])                    # [B, pairs]
    s = body_box_signed(c[:, i], R[:, i], h[:, i], c[:, j], R[:, j], h[:, j])
    out = ((eps_o - s).clamp_min(0) ** 2 * (val[:, i] & val[:, j] & pair)).sum(1)
    if walls is not None:
        cw, Rw, hw = walls
        W = len(cw)
        sw_ = body_box_signed(c[:, :, None].expand(B, KN, W, 3), R[:, :, None].expand(B, KN, W, 3, 3),
                              h[:, :, None].expand(B, KN, W, 3), cw.expand(B, KN, W, 3), Rw.expand(B, KN, W, 3, 3),
                              hw.expand(B, KN, W, 3))
        out = out + ((eps_o - sw_).clamp_min(0) ** 2 * val[:, :, None]).sum((1, 2))
    return out


class Terms:
    """Pair sets of one window for the Stage-2 objective (optimisation frames = 25 Hz)."""

    def __init__(self, geom, sw, M, Ds, Qsig, J0s, frames, dt, kkt=None, walls=None):
        self.dt = dt
        self.kkt = kkt                                    # kktterm.KKTTerm (spec F2) or None
        self.walls = None                                 # the window's room walls (overlap barrier), as tensors
        if walls:
            from ..cos.synth import boxes_arrays
            a = boxes_arrays(walls)
            self.walls = tuple(torch.as_tensor(a[k], dtype=torch.float32) for k in ("box_center", "box_rot", "box_half"))
        wM = sw.world(M)
        self.M_all = PairSet(geom, wM, None, frames)
        self.q = []
        for q in Qsig:
            wq = sw.world(q["q"])
            self.q.append(dict(name=q["name"], type=q["type"], weight=q["weight"], delta=J0s["M"] - J0s[q["name"]],
                               M=PairSet(geom, wM, q["mask"], frames), Q=PairSet(geom, wq, q["mask"], frames)))
        self.D = [PairSet(geom, sw.world(D), None, frames) for D in Ds]


def _flat(bx):
    B, K, N = bx["valid"].shape
    c = bx["c"].reshape(-1, 3); h = bx["h"].reshape(-1, 3); R = rotz_t(bx["psi"].reshape(-1))
    w = (bx["w"][..., None].expand(B, K, N) * bx["valid"]).reshape(-1)
    scene = torch.arange(B).repeat_interleave(K * N)
    return c, h, R, w, scene, bx["valid"].reshape(-1)


def phi_sum(ps, rows, c, R, h, w, scene, B, rho, dt):
    s, b, _, _ = ps.clear(rows, c, R, h)
    out = torch.zeros(B)
    if len(s):
        out = out.index_add(0, scene[b], w[b] * phi(s, rho) * dt)
    return out


def objective(sc, T_, hp, rho, tau, m_target, rows_cache):
    bx = sc.boxes(tau)
    c, h, R, w, scene, val = _flat(bx)
    B = sc.B
    rb = h.norm(dim=-1) * val
    def rows(key, ps):
        if key not in rows_cache:
            rows_cache[key] = ps.rows(c, rb, rows_cache["_cut"])
        return rows_cache[key]
    # contrastive NLL (review Fix-4 form) on masked pairs
    if T_.q:
        dphi = torch.stack([phi_sum(t["M"], rows(("qM", i), t["M"]), c, R, h, w, scene, B, rho, T_.dt)
                            - phi_sum(t["Q"], rows(("qQ", i), t["Q"]), c, R, h, w, scene, B, rho, T_.dt)
                            for i, t in enumerate(T_.q)], 1)
        delta = torch.tensor([t["delta"] for t in T_.q], dtype=torch.float32)
        wq = torch.tensor([t["weight"] for t in T_.q], dtype=torch.float32)
        nll = nll_fix4(dphi, delta, wq, hp["beta"])
        nll3 = nll_f3(dphi.detach(), delta, wq, hp["beta"])
    else:
        dphi = torch.zeros(B, 0); nll = torch.zeros(B); nll3 = torch.zeros(B)
    # clearance barrier on all of M's pairs
    rM = rows("M", T_.M_all)
    s, b, _, _ = T_.M_all.clear(rM, c, R, h)
    bar = torch.zeros(B)
    if len(s):
        # unweighted (Neon idea §1.3: gamma sum_{t,s,k} max(0, m + eps - s)^2): a box too close to M must move, it cannot
        # escape the barrier by switching its structure off
        bar = bar.index_add(0, scene[b], val[b].float() * (m_target[scene[b]] + EPS - s).clamp_min(0) ** 2)
    # soft whole-body D margin, phase-averaged. Rows: valid, non-support boxes only (unused slots and supports never
    # count as blocking D). An off structure cannot block D: its separation is shifted by (1 - w) * OFF_SHIFT.
    # pen = soft max penetration of D (tp-logsumexp of -s_eff), floored at -1 m (= "no box within the row cut-off").
    dm = torch.zeros(B)
    tp = 0.005
    keepD = val & ~bx["sup"].reshape(-1)
    for k, ps in enumerate(T_.D):
        rD = rows(("D", k), ps)
        s, b, _, _ = ps.clear(rD, c, R, h)
        pen = torch.full((B,), -1.)
        if len(s):
            m = keepD[b]
            s, b = s[m], b[m]
        if len(s):
            se = s + (1 - w[b]) * OFF_SHIFT
            z = torch.full((B,), -1e4).scatter_reduce(0, scene[b], -se / tp, "amax", include_self=True)
            ex = torch.zeros(B).index_add(0, scene[b], torch.exp(-se / tp - z[scene[b]]))
            has = torch.zeros(B, dtype=torch.bool); has[scene[b]] = True
            pen = torch.where(has, tp * (z + torch.log(ex.clamp_min(1e-30))), pen).clamp_min(-1.)
        dm = dm + (hp["delta"] - pen).clamp_min(0) / len(T_.D)
    mdl = bx["w"].sum(1)                                     # number of structures (review: supports are paid by C_sup)
    sup_vol = (8 * bx["h"].prod(-1) * bx["sup"] * bx["w"][..., None]).sum((1, 2)) / SUP_REF
    phys = r_phys(sc, bx, hp)
    ovb = overlap_barrier(bx, T_.walls, hp["eps_o"])
    L = nll + hp["gamma_D"] * dm + hp["lam0"] * mdl + hp["lam_phys"] * phys + hp["lam_sup"] * sup_vol \
        + hp["gamma"] * (bar + ovb)
    parts = dict(nll=nll, nll_f3=nll3, dmargin=dm, mdl=mdl, phys=phys, sup=sup_vol, barrier=bar, ovl_barrier=ovb,
                 dphi=dphi)
    if T_.kkt is not None and hp.get("kkt") and hp["eta_kkt"] > 0:
        # small KKT term (Formulation 2): normalised stance-projected residual, differentiable in the boxes
        gq = T_.kkt.gq(c, R, h, w, scene, B, rho, rows_cache["_cut"], create_graph=torch.is_grad_enabled())
        kres = T_.kkt.residual(gq)
        L = L + hp["eta_kkt"] * kres
        parts["kkt"] = kres
    return L, parts


def nll_boxes(T_, boxes, hp, rho):
    """Fix-4 and F3 NLL of a fixed box list (all given boxes, weight 1) on the Terms, and M's clearance to them."""
    from .explain import boxes_t
    if boxes:
        c, R, h = boxes_t(boxes)
    else:
        c, R, h = torch.zeros(0, 3), torch.zeros(0, 3, 3), torch.zeros(0, 3)
    w = torch.ones(len(c)); scene = torch.zeros(len(c), dtype=torch.long)
    dphi = []
    for t in T_.q:
        v = []
        for key in ("M", "Q"):
            if not len(c):
                v.append(torch.zeros(1)); continue
            ps = t[key]
            v.append(phi_sum(ps, ps.rows(c, h.norm(dim=-1), rho + 0.25), c, R, h, w, scene, 1, rho, T_.dt))
        dphi.append(v[0] - v[1])
    dphi = torch.stack(dphi, 1) if dphi else torch.zeros(1, 0)
    delta = torch.tensor([t["delta"] for t in T_.q], dtype=torch.float32)
    wq = torch.tensor([t["weight"] for t in T_.q], dtype=torch.float32)
    mclr = 9.
    if len(c):
        s, _, _, _ = T_.M_all.clear(T_.M_all.rows(c, h.norm(dim=-1), 0.5), c, R, h)
        mclr = float(s.min()) if len(s) else 9.
    return dict(nll_fix4=float(nll_fix4(dphi, delta, wq, hp["beta"])[0]), nll_f3=float(nll_f3(dphi, delta, wq, hp["beta"])[0]),
                m_clear=mclr, dphi=dphi[0].tolist())


class GroupAdam:
    """Adam with a per-parameter-column learning rate lr [10] applied to the update (scaling the gradient instead would
    be undone by Adam's normalisation); lr 0 freezes a column."""

    def __init__(self, p, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.b1, self.b2, self.eps = p, b1, b2, eps
        self.m = torch.zeros_like(p); self.v = torch.zeros_like(p); self.t = 0

    @torch.no_grad()
    def step(self, grad, lr):
        self.t += 1
        self.m.mul_(self.b1).add_(grad, alpha=1 - self.b1)
        self.v.mul_(self.b2).addcmul_(grad, grad, value=1 - self.b2)
        mh = self.m / (1 - self.b1 ** self.t); vh = self.v / (1 - self.b2 ** self.t)
        self.p.sub_(lr[None, None] * mh / (vh.sqrt() + self.eps))


def lr_columns(sc, hp):
    g = sc.groups()
    lr = torch.zeros(10)
    for k in g["u"] + g["v"] + g["z"] + g["sup"]:
        lr[k] = hp["lr"]
    lr[g["ang"]] = hp["lr_ang"]; lr[g["logit"]] = hp["lr_logit"]
    return g, lr


def optimize(sc, T_, hp, m_target, log=None):
    """Batched Adam with rho-homotopy, weight sharpening and the transverse-first schedule."""
    g, lr = lr_columns(sc, hp)
    steps = hp["steps"]
    opt = GroupAdam(sc.p)
    hist = []
    rows_cache = {"_cut": None}
    for it in range(steps):
        f = it / max(steps - 1, 1)
        rho = hp["rho0"] * (hp["rho1"] / hp["rho0"]) ** f
        tau = hp["tau0"] * (hp["tau1"] / hp["tau0"]) ** f
        if it % hp["refresh"] == 0:
            rows_cache.clear(); rows_cache["_cut"] = rho + hp["cull"]
        sc.p.grad = None
        L, parts = objective(sc, T_, hp, rho, tau, m_target, rows_cache)
        L.sum().backward()
        lrm = lr.clone()
        if f < hp["u_freeze"]:
            lrm[g["u"]] = 0.
        opt.step(sc.p.grad, lrm)
        if log is not None and (it % 20 == 0 or it == steps - 1):
            hist.append(dict(it=it, rho=rho, tau=tau, L=L.detach().tolist(),
                             **{k: v.detach().tolist() for k, v in parts.items() if k != "dphi"}))
    return hist


def kept(sc, tau=1e-3):
    """Copy of the scenes where only the structures that survive binarisation (w >= 0.5 at tau, as in to_boxes) are
    valid: objective(kept(sc), ..., tau) is L of the kept boxes, so dropped structures add no barrier / phys / overlap
    cost (candidate ranking, review fix 5)."""
    import copy
    k = copy.deepcopy(sc)
    with torch.no_grad():
        k.valid &= torch.sigmoid(sc.p.detach()[..., 9] / tau) >= 0.5
    return k


# ------------------------------------------------------------------------------------------------ post-processing
def to_boxes(sc, b, tau=1e-3):
    """COS-format box dicts of scene b with binarised weights (structures with w < 0.5 dropped)."""
    with torch.no_grad():
        bx = sc.boxes(tau)
    out = []
    for k in range(K_MAX):
        if not bool(sc.valid[b, k]) or float(bx["w"][b, k]) < 0.5:
            continue
        topo = TOPO[int(sc.topo[b, k])]
        for j in range(NB):
            if not bool(bx["valid"][b, k, j]):
                continue
            kind = topo if j == 0 else ("post" if topo == "bridge" else "leg" if topo == "table" else "cant_wall")
            out.append(dict(center=bx["c"][b, k, j].tolist(), half=bx["h"][b, k, j].tolist(),
                            yaw=float(bx["psi"][b, k, j]), role="support" if j > 0 else "main", kind=kind,
                            structure=k, support=j > 0))
    return out


def _arrays(boxes):
    from ..cos.synth import boxes_arrays
    return boxes_arrays(boxes)


def min_clear(geom, q, boxes, frames=None):
    if not boxes:
        return 10.
    body = Body(geom, q)
    return float(body.sep(boxes, frames)[0].min())


def seal(geom, M, boxes, walls, m_target, steps=10, cant_aspect=HP2["cant_aspect"]):
    """Corridor sealing: for every structure, push the faces whose normals are closest to the corridor's transverse
    (world y) direction outward toward the room walls, as far as M stays >= m_target clear (exact, 50 Hz) and no box
    overlaps another structure or a room wall; supports move with the faces (posts / legs at the slab ends, the
    cantilever wall). The extension limit is measured from the structure's outermost box (supports included).
    Cantilever: wall side only, and the wall half length grows to keep reach / wall length <= cant_aspect."""
    if not boxes or not walls:
        return boxes, []
    y_hi = min(w["center"][1] - w["half"][1] for w in walls if w["center"][1] > 0)
    y_lo = max(w["center"][1] + w["half"][1] for w in walls if w["center"][1] < 0)
    log = []
    structs = sorted({b["structure"] for b in boxes})
    body = Body(geom, M)
    for k in structs:
        for sgn in (1., -1.):
            cur = [dict(b) for b in boxes]
            main = next(b for b in cur if b["structure"] == k and not b["support"])
            if main["kind"] == "cantilever":
                wall = next(b for b in cur if b["structure"] == k and b["kind"] == "cant_wall")
                rel = np.array(wall["center"][:2]) - np.array(main["center"][:2])
                if np.sign(rel[1]) != sgn:
                    continue
            mine0 = [b for b in cur if b["structure"] == k]
            ext_max = (y_hi if sgn > 0 else -y_lo) - max(sgn * b["center"][1] + _y_extent(b) for b in mine0)
            if ext_max <= 0.01:
                continue
            lo, hi = 0., ext_max
            def grown(e):
                out = []
                for b in cur:
                    if b["structure"] != k:
                        out.append(b); continue
                    out.append(_grow_y(b, main, sgn, e, cant_aspect))
                return out
            def ok(e):
                g = grown(e)
                mine = [b for b in g if b["structure"] == k]
                if float(body.sep(mine)[0].min()) < m_target:
                    return False
                others = [b for b in g if b["structure"] != k] + list(walls)
                return _no_overlap(mine, others)
            if not ok(0.):
                continue
            for _ in range(steps):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if ok(mid) else (lo, mid)
            if lo > 0.005:
                boxes = grown(lo)
                log.append(dict(structure=k, side=sgn, ext=lo))
    return boxes, log


def _y_extent(b):
    """Half extent of box b along world y."""
    c, s = abs(math.cos(b["yaw"])), abs(math.sin(b["yaw"]))
    return s * b["half"][0] + c * b["half"][1]


def _grow_y(b, main, sgn, e, cant_aspect=HP2["cant_aspect"]):
    """Grow box b of the main element's structure by e along world y on side sgn: the main element's face moves by e
    (its local axis closest to y grows by e/2 and its centre shifts by e/2); supports at that side shift by e; a
    cantilever wall's half length grows to >= max(new slab hv / cant_aspect, new slab hu)."""
    b = dict(b); b["center"] = list(b["center"]); b["half"] = list(b["half"])
    c, s = math.cos(main["yaw"]), math.sin(main["yaw"])
    axes = np.array([[c, s], [-s, c]])                 # local u, v directions in world xy
    ax = int(np.argmax(np.abs(axes[:, 1])))            # local axis most aligned with world y
    d = axes[ax] * (1. if axes[ax, 1] >= 0 else -1.) * sgn      # outward direction of the face on side sgn
    if not b["support"]:
        b["half"][ax] += e / 2
        b["center"][0] += d[0] * e / 2; b["center"][1] += d[1] * e / 2
        return b
    rel = np.array(b["center"][:2]) - np.array(main["center"][:2])
    if rel @ d > 1e-6:
        b["center"][0] += d[0] * e; b["center"][1] += d[1] * e
    if b.get("kind") == "cant_wall":
        hu_new = main["half"][0] + (e / 2 if ax == 0 else 0.)
        hv_new = main["half"][1] + (e / 2 if ax == 1 else 0.)
        b["half"][0] = max(b["half"][0], hv_new / cant_aspect, hu_new)
    return b


def _box_sep(A, B_):
    """[len(A), len(B_)] exact signed separation between box lists (SAT; < 0 = overlap depth)."""
    from ..cos.synth import boxes_arrays
    a, b = boxes_arrays(A), boxes_arrays(B_)
    ca, Ra, ha = (torch.as_tensor(a[k], dtype=torch.float32) for k in ("box_center", "box_rot", "box_half"))
    cb, Rb, hb = (torch.as_tensor(b[k], dtype=torch.float32) for k in ("box_center", "box_rot", "box_half"))
    n, m = len(ca), len(cb)
    return body_box_signed(ca[:, None].expand(n, m, 3), Ra[:, None].expand(n, m, 3, 3), ha[:, None].expand(n, m, 3),
                           cb[None].expand(n, m, 3), Rb[None].expand(n, m, 3, 3), hb[None].expand(n, m, 3))


def _no_overlap(A, B_, tol=1e-6):
    if not A or not B_:
        return True
    return bool((_box_sep(A, B_) >= -tol).all())


def overlaps(boxes, tol=1e-4):
    """Non-overlap test of a final scene: every structure box (main / support) against the boxes of other structures,
    room walls and distractors, and the supports of one structure against each other (a support touching its own slab
    is the attachment, not an overlap). ok = no checked pair overlaps deeper than tol (finalize: OVERLAP_TOL = 1 cm).
    Returns (ok, min separation over the checked pairs, pairs deeper than tol)."""
    st = [i for i, b in enumerate(boxes) if b["role"] in ("main", "support")]
    if not st:
        return True, 10., []
    S = _box_sep([boxes[i] for i in st], boxes)
    bad, smin = [], 10.
    for a, i in enumerate(st):
        bi = boxes[i]
        for j, bj in enumerate(boxes):
            if j == i or (j in st and j < i):
                continue
            same = bj.get("structure") == bi.get("structure") and bj["role"] in ("main", "support")
            if same and not (bi.get("support") and bj.get("support")):
                continue
            v = float(S[a, j]); smin = min(smin, v)
            if v < -tol:
                bad.append(dict(a=i, b=j, kinds=[bi.get("kind"), bj.get("kind")], sep=v))
    return not bad, smin, bad


def _face_toward(geom, qf, prim, b):
    """(local axis, side, separation, unit normal in box coordinates) of the face of box b that faces primitive prim at
    the single frame qf [1, 36]: the box's outward normal at the closest point = -ds/dc (gradient of the exact signed
    separation w.r.t. the box centre), taken in box-local coordinates; the face is its largest component (review fix
    7: not the primitive centre). At an edge / corner contact the normal is oblique and one face move of d raises the
    clearance by only |n_ax| d, so a second shrink step can follow."""
    world, _ = geom.primitives(torch.as_tensor(qf, dtype=torch.float32))
    S = world["centers"].shape[1]
    m = torch.zeros(1, S, dtype=torch.bool); m[0, prim] = True
    ps = PairSet(geom, world, m)
    c = torch.tensor([b["center"]], dtype=torch.float32, requires_grad=True)
    h = torch.tensor([b["half"]], dtype=torch.float32)
    R = rotz_t(torch.tensor([b["yaw"]], dtype=torch.float32))
    s, _, _, _ = ps.clear(ps.rows(c.detach(), h.norm(dim=-1), 10.), c, R, h)
    g, = torch.autograd.grad(s.min(), c)
    cy, sy = math.cos(b["yaw"]), math.sin(b["yaw"])
    Rm = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    u = Rm.T @ (-g[0].numpy())
    ax = int(np.argmax(np.abs(u)))
    return ax, (1. if u[ax] >= 0 else -1.), float(s.min()), u / max(float(np.linalg.norm(u)), 1e-12)


def _shrink_face(boxes, bi, ax, sg, d):
    """Move face (ax, sg) of box bi inward by d; the supports of its structure follow a moved slab face (review fix
    7): posts / legs on that side shift with the face (a centred post is clipped to the face), a post / leg under a
    raised bottom grows up to it, a cantilever wall on that side shifts with it and its top follows a lowered top.
    Returns the new list, or None if a support would detach from its slab."""
    boxes = [dict(x, center=list(x["center"]), half=list(x["half"])) for x in boxes]
    b = boxes[bi]
    cy, sy = math.cos(b["yaw"]), math.sin(b["yaw"])
    Rm = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    old_c, old_h = np.array(b["center"]), np.array(b["half"])
    b["half"][ax] -= d / 2
    b["center"] = (old_c + Rm[:, ax] * (-sg * d / 2)).tolist()
    if b.get("support"):
        main = next((x for x in boxes if x.get("structure") == b.get("structure") and x["role"] == "main"), None)
        if main is not None and float(_box_sep([b], [main])[0, 0]) > 1e-4:
            return None                                          # the attachment face itself was cut away
        return boxes
    if b["role"] != "main":
        return boxes
    face_old = old_c + Rm[:, ax] * sg * old_h[ax]               # a point on the old face plane
    for x in boxes:
        if x is b or not x.get("support") or x.get("structure") != b.get("structure"):
            continue
        xc = np.array(x["center"]); r = Rm.T @ (xc - old_c)
        if ax == 2:
            top = xc[2] + x["half"][2]
            if sg < 0 and abs(top - (old_c[2] - old_h[2])) < 2e-3 and x["kind"] != "cant_wall":
                x["half"][2] += d / 2; x["center"][2] += d / 2          # post / leg grows up to the raised bottom
            elif sg > 0 and x["kind"] == "cant_wall" and abs(top - (old_c[2] + old_h[2])) < 2e-3:
                x["half"][2] -= d / 2; x["center"][2] -= d / 2          # wall top follows the lowered slab top
            continue
        if r[ax] * sg > 1e-6:                                    # on the moved side: rigid shift with the face
            x["center"] = (xc - Rm[:, ax] * sg * d).tolist()
        elif x["kind"] != "cant_wall":                           # centred post: clip what sticks out of the new face
            out = sg * r[ax] + x["half"][ax] - (old_h[ax] - d)
            if out > 1e-6:
                x["half"][ax] -= out / 2
                x["center"] = (xc - Rm[:, ax] * sg * out / 2).tolist()
    return boxes


def shrink_verify(geom, M, Dst, boxes, max_iter=10, min_thick=0.04, tol=0.01):
    """Exact 100 Hz synth.verify; for violations < tol, minimal face-normal shrink of the offending box (the face whose
    outward normal is the separating direction at the closest point moves inward by the deficit + 1 mm; supports of
    the structure follow), re-verified; reject when a thickness drops below min_thick or the violation is >= tol."""
    from ..cos.synth import upsample
    log = []
    pre = None
    Mq = upsample(M)
    Mu = Body(geom, Mq)

    def out(ok, **kw):
        return dict(ok=ok, shrinks=log, shrunk=bool(log), pre_violation=pre, shrink_total=float(sum(x["by"] for x in log)),
                    **kw)
    for it in range(max_iter + 1):
        v = verify(geom, M, Dst, boxes)
        if pre is None:
            pre = float(max(0., MARGIN - v["m_clear"]))                # max violation before any shrink (m)
        if v["m_clear"] >= MARGIN:
            return boxes, v, out(True)
        deficit = MARGIN - v["m_clear"]
        if deficit >= tol or it == max_iter:
            return boxes, v, out(False, reason=f"violation {deficit * 100:.1f} cm")
        val, arg = Mu.sep(boxes)                                   # [N100, B] separation, arg = closest primitive
        t, bi = np.unravel_index(int(np.argmin(val)), val.shape)
        prim = int(arg[t, bi])
        b = boxes[bi]
        ax, sg, _, nrm = _face_toward(geom, Mq[t:t + 1], prim, b)
        d = deficit + 0.001
        if ax == 2 and b["center"][2] - b["half"][2] < 1e-3 and sg < 0:
            return boxes, v, out(False, reason="violation below a grounded box")
        if 2 * (b["half"][ax] - d / 2) < min_thick:
            return boxes, v, out(False, reason="thickness < 4 cm after shrink")
        nb = _shrink_face(boxes, bi, ax, sg, d)
        if nb is None:
            return boxes, v, out(False, reason="support attachment face would move")
        boxes = nb
        log.append(dict(box=int(bi), axis=ax, side=sg, by=d, kind=b.get("kind"), normal=[float(x) for x in nrm]))
    return boxes, v, out(False, reason="max shrink iterations")


def window_walls(geom, M, Dst, rng):
    """The window's two COS room walls (synth.room_walls), drawn once before Stage 2 so that the overlap barrier and
    finalize see the same walls."""
    xr = (float(min(M[:, 0].min(), 0.)) - 1.0, float(M[:, 0].max()) + 1.0)
    return room_walls(Body(geom, M), Body(geom, Dst), rng, xr)


def finalize(geom, M, Dst, boxes, rng, m_target, walls=None):
    """Room walls (COS rule; the window's walls when given), corridor sealing, distractors (COS rule), 100 Hz
    verification with shrink, hard thickness reject, overlap reject only beyond OVERLAP_TOL = 1 cm (max overlap logged)."""
    Mb, Db = Body(geom, M), Body(geom, Dst)
    xr = (float(min(M[:, 0].min(), 0.)) - 1.0, float(M[:, 0].max()) + 1.0)
    walls = [dict(w) for w in walls] if walls else room_walls(Mb, Db, rng, xr)
    boxes, seal_log = seal(geom, M, boxes, walls, m_target)
    struct = list(boxes)                                          # main elements and their supports
    dis = distractors(Mb, Db, struct, rng, x_range=xr) if struct else []
    allb = struct + dis + walls
    allb, ver, sh = shrink_verify(geom, M, Dst, allb)
    thick_ok = all(2 * min(b["half"]) >= 0.04 - 1e-6 for b in allb if b["role"] in ("main", "support"))
    overlap_ok, overlap_min, overlap_bad = overlaps(allb, tol=OVERLAP_TOL)
    ok = bool(sh["ok"] and thick_ok and overlap_ok)
    return allb, dict(verify=ver, shrink=sh, seal=seal_log, thick_ok=thick_ok, overlap_ok=overlap_ok,
                      overlap_min=overlap_min, overlap_max=max(0., -overlap_min), overlap_tol=OVERLAP_TOL,
                      overlaps=overlap_bad, ok=ok)
