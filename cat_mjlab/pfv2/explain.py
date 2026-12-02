"""Spec J: explanation counting and REJECT (review Fix 1.2 and Fix 5).

Every blocking check is at 100 Hz (synth.upsample) on q's relaxed-part / frame mask (dilated +-2 frames at 50 Hz;
a 100 Hz frame is masked when either neighbouring 50 Hz frame is) against the MAIN boxes only:
    pen_q = max over masked (t, s) of [-d(p_s(q_t), O_main)]_+ ;  q is blocked when pen_q > delta (3 cm).
REJECT (distinct from FAIL = no verified scene) when any of
    c_bar < c_min      temporal coverage: c_q = share of q's deviating frames within tau_a = 0.4 s of a blocked frame
    R2_KKT < R2_min    variance of the stance-projected Euler-Lagrange residual explained by the box field (spec E)
    align < align_min  sum <push, displacement> / sum |push| |displacement| over the deviating pairs of M, push =
                       -grad_{p_s} Phi(M; boxes) on each primitive, displacement = p_s(M) - p_s(q)
Thresholds are calibrated on TRAIN COS windows vs TRAIN gesture windows (step 3); a clip-name filter may only be
reported separately as a complement.
"""
from __future__ import annotations

import numpy as np
import torch

from ..cos.synth import MIN_PEN, upsample
from .geom import phi, rotz_t
from .pairs import PairSet

TAU_A = 0.4
REJ = dict(c_min=0.65, r2_min=0.25, align_min=0.20)


def boxes_t(boxes):
    c = torch.tensor([b["center"] for b in boxes], dtype=torch.float32)
    h = torch.tensor([b["half"] for b in boxes], dtype=torch.float32)
    R = rotz_t(torch.tensor([b["yaw"] for b in boxes], dtype=torch.float32))
    return c, R, h


def mask100(mask):
    T = len(mask)
    i = np.arange(2 * (T - 1) + 1)
    return mask[i // 2] | mask[np.minimum((i + 1) // 2, T - 1)]


def masked_pen(geom, sw, q, boxes):
    """(pen_q, per-frame pen at 50 Hz [T]) at 100 Hz against the main boxes."""
    main = [b for b in boxes if b["role"] == "main"]
    T = len(q["q"])
    if not main or not q["mask"].any():
        return 0., np.zeros(T)
    qu = upsample(q["q"]); mu = mask100(q["mask"])
    ps = PairSet(geom, sw.world(qu), mu)
    c, R, h = boxes_t(main)
    rows = ps.rows(c, h.norm(dim=-1), 0.05)
    s, b, meta, _ = ps.clear(rows, c, R, h)
    if not len(s):
        return 0., np.zeros(T)
    fr = torch.cat([ps.k[kind]["f"][p] for kind, p in meta])
    pen_t = torch.zeros(len(qu)).scatter_reduce(0, fr, (-s).clamp_min(0), "amax", include_self=True).numpy()
    pen50 = np.maximum(pen_t[0::2], np.r_[pen_t[1::2], 0.][:T])
    return float(pen_t.max()), pen50


def coverage(q, pen50, delta=MIN_PEN, tau_a=TAU_A, dt=0.02):
    dev = np.where(q["mask"].any(1))[0]
    blk = np.where(pen50 > delta)[0]
    if not len(dev):
        return 1.
    if not len(blk):
        return 0.
    k = int(round(tau_a / dt))
    d = np.abs(dev[:, None] - blk[None]).min(1)
    return float((d <= k).mean())


def alignment(geom, sw, M, Qsig, boxes, rho):
    """Push / displacement alignment over the deviating pairs (centre gradients of Phi at M)."""
    main = [b for b in boxes if b["role"] == "main"]
    if not main or not Qsig:
        return float("nan")
    c, R, h = boxes_t(main)
    wM = sw.world(M)
    num = den = 0.
    for q in Qsig:
        ps = PairSet(geom, wM, q["mask"])
        rows = ps.rows(c, h.norm(dim=-1), rho)
        s, b, meta, leaves = ps.clear(rows, c, R, h, leaf=True)
        if not len(s):
            continue
        tot = phi(s, rho).sum()
        grads = torch.autograd.grad(tot, [x for _, _, xs in leaves for x in xs], allow_unused=True)
        gi = 0
        wq = sw.world(q["q"])
        for kind, p, xs in leaves:
            d = ps.k[kind]
            f, sh = d["f"][p], d["s"][p]
            if kind == "capsule":
                force = -(grads[gi] + grads[gi + 1]); gi += 2
            elif kind == "sphere":
                force = -grads[gi]; gi += 1
            else:
                force = -grads[gi]; gi += 2
            disp = wM["centers"][f, sh] - wq["centers"][f, sh]
            num += float((force * disp).sum())
            den += float((force.norm(dim=-1) * disp.norm(dim=-1)).sum())
    return num / den if den > 0 else float("nan")


def explain(geom, sw, M, Qsig, boxes, rho, kkt=None, thresholds=REJ):
    per_q, cs, ws = {}, [], []
    for q in Qsig:
        pen, pen50 = masked_pen(geom, sw, q, boxes)
        cq = coverage(q, pen50)
        per_q[q["name"]] = dict(pen=pen, blocked=pen > MIN_PEN, c=cq, type=q["type"])
        cs.append(cq); ws.append(q["weight"])
    cbar = float(np.average(cs, weights=ws)) if cs else float("nan")
    # c_bar is not defined further in the review; reported both ways: over all significant q (used for REJECT) and over
    # the q the scene blocks at least once
    bl = [(v["c"], q["weight"]) for q, v in zip(Qsig, per_q.values()) if v["blocked"]]
    cbar_blk = float(np.average([x for x, _ in bl], weights=[y for _, y in bl])) if bl else float("nan")
    al = alignment(geom, sw, M, Qsig, boxes, rho)
    r2 = kkt(boxes) if kkt is not None else None
    types = sorted({q["type"] for q in Qsig})
    blocked_types = sorted({v["type"] for v in per_q.values() if v["blocked"]})
    reasons = []
    if cs and cbar < thresholds["c_min"]:
        reasons.append("coverage")
    if r2 is not None and r2 < thresholds["r2_min"]:
        reasons.append("r2_kkt")
    if not np.isnan(al) and al < thresholds["align_min"]:
        reasons.append("align")
    return dict(per_q=per_q, c_bar=cbar, c_bar_blocked=cbar_blk, align=al, r2_kkt=r2, sig_types=types, blocked_types=blocked_types,
                explained=len(blocked_types), reject=bool(reasons), reject_reasons=reasons)
