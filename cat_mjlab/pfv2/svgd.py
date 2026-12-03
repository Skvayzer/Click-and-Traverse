"""Spec I: Variant 2, Stein variational gradient descent over box-set particles (Neon idea §5 Variant 2; Liu & Wang 2016).

P = 6 particles (3 grounded + 3 overhead / hybrid topologies, stage2.Scenes rows) targeting
    p(theta | M) ∝ exp(-gamma_post * L(theta)),   L = the Stage-2 objective of each particle (stage2.objective),
with the SVGD direction
    phi(x_i) = 1/P sum_j [ k(x_j, x_i) grad_{x_j} log p(x_j) + grad_{x_j} k(x_j, x_i) ],
    k(x, y) = exp(-|S (x - y)|^2 / h),  h = median of the pairwise squared distances / log(P + 1)  (median heuristic),
x = a particle's raw parameters [K_MAX, 10] flattened (structures that do not exist are masked out of the distance),
S = per-parameter scale (metres for positions / extents, 1/0.5 rad for angles, 1/4 for weight logits). The step uses the
same per-group learning rates, rho / tau homotopy and transverse-first schedule as Stage 2 (Adam on -phi). All particles
share the window's m_target ~ U(0.055, 0.14) m (review fix 4, 2026-12-03; was one draw per particle). After the run every particle is finalised like a Stage-2 restart (walls,
sealing, distractors, 100 Hz verify + shrink, explanation); verified particles are de-duplicated (two scenes are the same
when every structure box (main or support) of one has a box of the other with centre distance < 0.10 m and half-size difference < 0.10 m),
giving the 3-6 distinct verified scenes of PF-SVGD; PF-MAP of this run is the verified particle with the lowest L.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import stage2

SCALE = torch.tensor([1., 1., 2., 1., 1., 1., 1., 1., 1., 0.25])      # 1 / (0.5 rad) for dpsi, 1/4 for the logit


def rbf(X, mask):
    """X [P, D] scaled particles, mask [P, D] -> K [P, P], grad_K [P(j), P(i), D] = d k(x_j, x_i) / d x_j."""
    P = X.shape[0]
    diff = X[:, None] - X[None]                                           # [j, i, D] = x_j - x_i
    m = (mask[:, None] & mask[None]).float()
    d2 = (diff ** 2 * m).sum(-1)
    iu = torch.triu_indices(P, P, 1)
    med = d2[iu[0], iu[1]].median() if P > 1 else torch.tensor(1.)
    h = torch.clamp(med / math.log(P + 1), min=1e-6)
    K = torch.exp(-d2 / h)
    gK = -2. / h * diff * m * K[..., None]
    return K, gK, float(h)


def run(sc, T_, hp, m_target, gamma_post=1.0, log=None):
    """SVGD over the B = P particles of Scenes sc (in place). Returns history."""
    g, lr = stage2.lr_columns(sc, hp)
    steps = hp["steps"]
    opt = stage2.GroupAdam(sc.p)
    mask = sc.valid[..., None].expand(-1, -1, 10).reshape(sc.B, -1)
    hist = []
    rows_cache = {"_cut": None}
    P = sc.B
    for it in range(steps):
        f = it / max(steps - 1, 1)
        rho = hp["rho0"] * (hp["rho1"] / hp["rho0"]) ** f
        tau = hp["tau0"] * (hp["tau1"] / hp["tau0"]) ** f
        if it % hp["refresh"] == 0:
            rows_cache.clear(); rows_cache["_cut"] = rho + hp["cull"]
        sc.p.grad = None
        L, parts = stage2.objective(sc, T_, hp, rho, tau, m_target, rows_cache)
        L.sum().backward()
        with torch.no_grad():
            glogp = -gamma_post * sc.p.grad.reshape(P, -1) / SCALE.repeat(stage2.K_MAX)[None]   # in scaled coords
            X = (sc.p * SCALE).reshape(P, -1)
            K, gK, h = rbf(X, mask)
            phi = (K[..., None] * glogp[:, None]).sum(0) / P + gK.sum(0) / P                    # [i, D]
            direction = (phi * SCALE.repeat(stage2.K_MAX)[None] ** -1 * mask).reshape_as(sc.p)  # back to raw coords
            lrm = lr.clone()
            if f < hp["u_freeze"]:
                lrm[g["u"]] = 0.
        opt.step(-direction, lrm)
        if log is not None and (it % 20 == 0 or it == steps - 1):
            hist.append(dict(it=it, rho=rho, tau=tau, h=h, L=L.detach().tolist(),
                             kmean=float((K.sum() - P) / max(P * (P - 1), 1))))
    return hist


def same_scene(a, b, tol=0.10):
    A = [x for x in a if x.get("role") in ("main", "support")]; B = [x for x in b if x.get("role") in ("main", "support")]
    if len(A) != len(B):
        return False
    for x in A:
        if not any(np.linalg.norm(np.subtract(x["center"], y["center"])) < tol
                   and np.abs(np.subtract(x["half"], y["half"])).max() < tol for y in B):
            return False
    return True


def distinct(cands):
    """Verified candidates sorted by L, near-duplicates removed."""
    out = []
    for c in sorted(cands, key=lambda c: c["L"]):
        if not any(same_scene(c["boxes"], o["boxes"]) for o in out):
            out.append(c)
    return out
