"""Spec B: the counterfactual ensemble Q(M) (Neon idea §1.2 Formulation 3, §6; review Fixes 1.2, 2.2, 3.2).

Every counterfactual is a full qpos trajectory q [T, 36] (so FK, J0 and the KKT residual apply to it) with
  part     the proxy primitives it relaxes (its relaxed-part set),
  mask     [T, S] bool: relaxed-part primitives at the frames where they moved >= tau_dev from M, window edges excluded,
           dilated +-2 frames (review Fix 1.2); every blocking check and every Phi(q) evaluation uses only these pairs,
  weight   w_q in the contrastive loss: 1/4 for each of the 4 phases of a phase-averaged type (D, blends), else 1.
Members
  D0-D3            D_geo at the 4 phases (phase-averaged)                                      part: trunk + head
  blend60/80_k     (1 - a) D_k + a M, a in {0.6, 0.8}, each phase k (phase-averaged)          part: trunk + head
  upright          head/trunk height + knee crouch: pelvis height, root tilt, waist roll/pitch and leg joints of D*
                   (M's heading kept)                                                           part: trunk + head
  arm_L, arm_R     one arm's joints set to the multi-subject neutral hanging arm (ensemble mean of the gait bank v2
                   arm joints over all cycles and phases; review Fix 3.2), not the window median   part: that arm + hand
  feet             swing foot back to normal clearance (<= floor + 10 cm) by damped least-squares leg IK on TorchFK
                   (hip pitch/roll, knee, ankle pitch/roll; foot xy and sole orientation kept)   part: feet + legs
  yaw              anticipatory-lead crab angle (review Fix 2.2): alpha_crab(t) = min_{tau in [-0.2, 0.6] s}
                   |wrap(theta_torso(t) - theta_path(t + tau))|, theta_path = Savitzky-Golay tangent of M's pelvis path,
                   theta_torso from the torso_link xmat; relaxed only at interior frames t in [0.6 s, T - 0.6 s] with
                   path speed > 0.25 m/s and alpha_crab in [35, 110] deg, back to theta_path(t + tau*) (no self-median),
                   via WAIST_YAW (remainder beyond its limit on the root yaw), cosine-tapered over 0.2 s at region ends
                                                                                                part: trunk + head + shoulders
  lateral          pelvis lateral back to the elastic default path: root xy(t) = p̄*(t)        part: all
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..cos.default_motion import qmul, qyaw, yaw_of_q
from .motion import DT, tangent, wrap

LEG = list(range(7, 19)); LEG_L = list(range(7, 13)); LEG_R = list(range(13, 19))
WAIST_YAW, WAIST_RP = 19, [20, 21]
ARM_L = list(range(22, 29)); ARM_R = list(range(29, 36))
ARM_SHAPES = dict(arm_L=list(range(19, 27)), arm_R=list(range(27, 35)))
SHOULDERS = [19, 20, 27, 28]                       # shoulder pitch / roll capsules
TRUNK_HEAD = (2, 3)
EDGE = 15                                          # frames (0.3 s) at each window end whose deviations do not count
Z_SWING = 0.10
TAU_DEV = 0.10
CRAB_LO, CRAB_HI = math.radians(35), math.radians(110)
LEAD = (-0.2, 0.6)
INTERIOR = 0.6
CRAB_SPEED = 0.25
TAPER = 0.2


def nlerp(qa, qb, a):
    qb = np.where((qa * qb).sum(-1, keepdims=True) < 0, -qb, qb)
    r = (1 - a) * qa + a * qb
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def blend(D, M, a):
    q = M.copy()
    q[:, :3] = (1 - a) * D[:, :3] + a * M[:, :3]
    q[:, 3:7] = nlerp(D[:, 3:7], M[:, 3:7], a)
    q[:, 7:] = (1 - a) * D[:, 7:] + a * M[:, 7:]
    return q


def taper_weights(active, n_taper):
    """[T] in [0, 1]: 1 on active frames, cosine ramps of n_taper frames outside them (so q stays smooth)."""
    w = active.astype(float)
    if n_taper <= 0 or not active.any():
        return w
    idx = np.where(active)[0]
    dist = np.full(len(active), np.inf)
    for i in range(len(active)):
        dist[i] = np.abs(idx - i).min()
    ramp = np.where(dist <= n_taper, 0.5 * (1 + np.cos(np.pi * dist / (n_taper + 1))), 0.)
    return np.where(active, 1., ramp)


# ------------------------------------------------------------------------------------------------------- relaxations
def upright(M, Dst):
    q = M.copy()
    yM = yaw_of_q(M[:, 3:7]); yD = yaw_of_q(Dst[:, 3:7])
    q[:, 2] = Dst[:, 2]
    q[:, 3:7] = qmul(qyaw(yM), qmul(qyaw(-yD), Dst[:, 3:7]))
    q[:, WAIST_RP] = Dst[:, WAIST_RP]
    q[:, LEG] = Dst[:, LEG]
    return q


def arm_neutral(M, idx, neutral):
    q = M.copy(); q[:, idx] = neutral[None]
    return q


def crab(geom, M, speed_min=CRAB_SPEED):
    """alpha_crab(t), the signed relaxation dpsi(t) toward theta_path(t + tau*), and the relaxable-frame mask."""
    T = len(M)
    d, th_path = tangent(M[:, :2])
    sp = np.linalg.norm(d, axis=1)
    _, xmat = geom.fk(torch.as_tensor(M, dtype=torch.float32))
    R = xmat[:, geom.body["torso_link"]].numpy()
    th_t = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    lo, hi = int(round(LEAD[0] / DT)), int(round(LEAD[1] / DT))
    best = np.full(T, np.inf); dpsi = np.zeros(T)
    for k in range(lo, hi + 1):
        j = np.clip(np.arange(T) + k, 0, T - 1)
        e = wrap(th_path[j] - th_t)
        better = np.abs(e) < best
        best = np.where(better, np.abs(e), best); dpsi = np.where(better, e, dpsi)
    t = np.arange(T) * DT
    interior = (t >= INTERIOR) & (t <= (T - 1) * DT - INTERIOR)
    ok = interior & (sp > speed_min) & (best >= CRAB_LO) & (best <= CRAB_HI)
    return best, dpsi, ok


def yaw_relax(geom, M):
    alpha, dpsi, ok = crab(geom, M)
    w = taper_weights(ok, int(round(TAPER / DT)))
    dps = dpsi * w
    q = M.copy()
    lo, hi = geom.model.jnt_range[13]                                  # waist_yaw_joint
    wy = np.clip(M[:, WAIST_YAW] + dps, lo, hi)
    rest = dps - (wy - M[:, WAIST_YAW])
    q[:, WAIST_YAW] = wy
    q[:, 3:7] = qmul(qyaw(rest), M[:, 3:7])
    return q, dict(alpha_crab=alpha, relax_frames=ok, dpsi=dps)


def lateral(M, pbar):
    q = M.copy(); q[:, :2] = pbar
    return q


def feet_ik(geom, M, floor, iters=25, damp=1e-3):
    """Swing foot back to normal clearance: per frame and side, where the foot's lowest proxy point is above
    floor + Z_SWING, lower the ankle-roll body by the excess with damped least squares on the leg joints
    (hip pitch, hip roll, knee, ankle pitch, ankle roll), keeping the foot's xy and its sole orientation (z axis)."""
    from ..cos.features import _extent
    q = torch.as_tensor(M, dtype=torch.float32).clone()
    world, _ = geom.primitives(q)
    lo = _extent(world, geom.compiled)[0]
    feet_shapes = ([5, 6, 7], [12, 13, 14])
    out = q.clone()
    info = {}
    for side, (legs, body) in enumerate(((LEG_L, "left_ankle_roll_link"), (LEG_R, "right_ankle_roll_link"))):
        zb = lo[:, feet_shapes[side], 2].amin(1)
        lift = (zb - (floor + Z_SWING)).clamp_min(0)
        fr = torch.nonzero(lift > 1e-4).flatten()
        info[f"frames_{side}"] = int(len(fr))
        if not len(fr):
            continue
        bi = geom.body[body]
        dofs = [legs[0], legs[1], legs[3], legs[4], legs[5]]
        x = q[fr].clone()
        xpos0, xmat0 = geom.fk(x)
        target_p = xpos0[:, bi].clone(); target_p[:, 2] -= lift[fr]
        target_z = xmat0[:, bi, :, 2].clone()
        for _ in range(iters):
            th = x[:, dofs].clone().requires_grad_(True)
            xx = x.clone(); xx[:, dofs] = th
            xp, xm = geom.fk(xx)
            e = torch.cat([xp[:, bi] - target_p, xm[:, bi, :, 2] - target_z], -1)          # [n, 6]
            J = torch.stack([torch.autograd.grad(e[:, k].sum(), th, retain_graph=True)[0] for k in range(6)], 1)  # [n,6,5]
            JT = J.transpose(1, 2)
            step = torch.linalg.solve(JT @ J + damp * torch.eye(5), -(JT @ e[..., None]))[..., 0]
            x[:, dofs] = (th + step).detach()
            for k, j in enumerate(dofs):
                lo_, hi_ = geom.model.jnt_range[j - 6]
                x[:, j] = x[:, j].clamp(float(lo_), float(hi_))
        out[fr] = x
        xp, _ = geom.fk(x)
        info[f"residual_{side}"] = float((xp[:, bi] - target_p).norm(dim=-1).max())
    return out.numpy().astype(np.float64), info


# ------------------------------------------------------------------------------------------------------- masks
def part_shapes(geom, part):
    reg = geom.region_of_shape.numpy()
    if isinstance(part, str) and part in ARM_SHAPES:
        return np.array(ARM_SHAPES[part])
    if part == "trunk_head_shoulders":
        return np.array(sorted(set(np.where(np.isin(reg, TRUNK_HEAD))[0]) | set(SHOULDERS)))
    return np.where(np.isin(reg, part))[0]


def dev_mask(geom, M, q, shapes, *, tau=TAU_DEV, edge=EDGE, dilate=2, wM=None):
    """[T, S] relaxed-part primitives at frames where they moved >= tau from M (centre or capsule-end displacement),
    window edges excluded, dilated +-dilate frames."""
    wM = geom.primitives(torch.as_tensor(M, dtype=torch.float32))[0] if wM is None else wM
    wq = geom.primitives(torch.as_tensor(q, dtype=torch.float32))[0]
    disp = (wM["centers"] - wq["centers"]).norm(dim=-1)
    disp = torch.maximum(disp, (wM["endpoints"] - wq["endpoints"]).norm(dim=-1).amax(-1))
    T, S = disp.shape
    m = torch.zeros(T, S, dtype=torch.bool)
    sel = torch.zeros(S, dtype=torch.bool); sel[torch.as_tensor(shapes)] = True
    core = (disp >= tau) & sel[None]
    if edge:
        core[:edge] = False; core[T - edge:] = False
    for k in range(-dilate, dilate + 1):
        a, b = max(0, k), T + min(0, k)
        m[a:b] |= core[a - k:b - k]
    return m.numpy(), disp.numpy()


def build(geom, M, ds, *, neutral_arm, floor, wM=None):
    """Q(M) for one window. ds = motion.default_set(...) output."""
    Ds, ks = ds["Ds"], ds["k_star"]
    Dst = Ds[ks]
    wM = geom.primitives(torch.as_tensor(M, dtype=torch.float32))[0] if wM is None else wM
    th = part_shapes(geom, TRUNK_HEAD)
    out = []

    def add(name, kind, typ, q, part, shapes, weight, **extra):
        mask, disp = dev_mask(geom, M, q, shapes, wM=wM)
        out.append(dict(name=name, kind=kind, type=typ, q=q, part=part, shapes=np.asarray(shapes), mask=mask,
                        weight=weight, disp=disp, **extra))

    for k, D in enumerate(Ds):
        add(f"D{k}", "global", "D", D, "trunk_head", th, 0.25, phase=k)
    for a in (0.6, 0.8):
        for k, D in enumerate(Ds):
            add(f"blend{int(a * 100)}_{k}", "global", f"blend{int(a * 100)}", blend(D, M, a), "trunk_head", th, 0.25,
                phase=k, alpha=a)
    add("upright", "regional", "upright", upright(M, Dst), "trunk_head", th, 1.)
    for nm, idx in (("arm_L", ARM_L), ("arm_R", ARM_R)):
        add(nm, "regional", nm, arm_neutral(M, idx, neutral_arm[0 if nm == "arm_L" else 1]), nm, ARM_SHAPES[nm], 1.)
    qf, finfo = feet_ik(geom, M, floor)
    add("feet", "regional", "feet", qf, "feet_legs", part_shapes(geom, (0, 1)), 1., ik=finfo)
    qy, yinfo = yaw_relax(geom, M)
    add("yaw", "regional", "yaw", qy, "trunk_head_shoulders", part_shapes(geom, "trunk_head_shoulders"), 1.,
        crab=dict(frames=int(yinfo["relax_frames"].sum()), max_deg=float(np.degrees(np.abs(yinfo["dpsi"]).max()))))
    add("lateral", "regional", "lateral", lateral(M, ds["pbar"]), "all", np.arange(geom.n_shapes), 1.)
    return out
