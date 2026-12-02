"""Spec A: inputs and the default motion (docs/cos_pf_v2.md §A).

- Gait bank v2: stride cycles from steady straight upright walking in TRAIN takes of the motion library, built with the v1
  rules of cat_mjlab/cos/default_motion.build_gait_bank plus the review's Fix-1 QC (vertical closure |z_P - z_0| <= 2 cm,
  ptp(z) <= 8 cm, stance-foot sole height variation <= 3 cm, top_body in [1.22, 1.38] m after aligning the median
  stance-foot sole height to the physical floor). Each cycle records its path speed.
- Cycle choice by PATH speed v_path = (1 / (T dt)) sum_t |p_{t+1} - p_t| (not chord speed), never a cycle of the window's
  own take.
- Default path p̄*: elastic minimum-bending-energy curve with fixed end points and end tangents (review Fix 2):
      min 1/2 int |p̄ - p|^2 dt + lambda_bend / 2 int |p̄''|^2 dt   s.t. p̄(0) = p(0), p̄(T) = p(T), p̄'(0) || u0, p̄'(T) || uT
  solved exactly as an equality-constrained quadratic program (sparse KKT system) on the 50 Hz samples.
- D_geo(M): the cycle placed along p̄* (arc-length station = running max of p̄*'s arc length up to t; heading = p̄*
  tangent), at 4 phases {0, .25, .5, .75}; vertical alignment by the median stance-foot sole height of M.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.signal import savgol_filter

from ..cos.default_motion import qmul, qyaw, yaw_of_q
from ..cos.events import EXCLUDE, smooth

DT = 0.02
PHYS_FLOOR = -0.010                     # proxy lowest foot point of physical (SONIC-tracked) rollouts (cos_clean amendment 1)
QC = dict(closure=0.02, ptp_z=0.08, stance_var=0.03, top_lo=1.22, top_hi=1.38)
NULL_EXCLUDE = re.compile(r"turn|circle|backward|shuffle|moonwalk", re.I)
PHASES = (0., .25, .5, .75)
LIB = Path.home() / "nat_data/library"
SOURCES = ("lafan1", "amass_gmr", "ember", "phuma_full")


def take_of(clip):
    return re.sub(r"(__r\d+)$", "", clip)


def split_of(take):
    h = int(hashlib.sha1(take.encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else ("val" if h < 15 else "train")


def seed_of(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------------------------------- kinematics
class Kin:
    """Proxy-geometry features used by spec A (stance-foot sole height, top of head + trunk)."""

    def __init__(self, ff=None):
        from ..cos.features import FrameFeatures
        self.ff = ff or FrameFeatures()
        self.g = self.ff.g

    def feats(self, q):
        return self.ff(np.asarray(q, dtype=np.float64))

    def stance_sole(self, q=None, f=None):
        """[T] height of the lowest foot-proxy point (the stance foot's sole) per frame."""
        f = self.feats(q) if f is None else f
        return f["foot_z"].min(1)


def path_speed(p):
    """v_path = (1 / (T dt)) sum_t |p_{t+1} - p_t| over the window's root xy samples p [T, 2]."""
    p = np.asarray(p)[:, :2]
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / (len(p) * DT))


# ----------------------------------------------------------------------------------------------------- gait bank v2
def cycle_qc(kin, cyc_q):
    """Fix-1 QC of one closed cycle cyc_q [P + 1, 36] (last frame = closing frame). Returns (record, dz) where dz aligns
    the median stance-foot sole height to PHYS_FLOOR."""
    f = kin.feats(cyc_q[:-1])
    stance = f["foot_z"].min(1)
    dz = PHYS_FLOOR - float(np.median(stance))
    top = f["top_body"] + dz
    z = cyc_q[:, 2]
    r = dict(closure=float(abs(z[-1] - z[0])), wrap_jump=float(abs(z[-2] - z[0])), ptp_z=float(np.ptp(z[:-1])),
             stance_var=float(np.ptp(stance)), top_min=float(top.min()), top_max=float(top.max()))
    r["fail"] = [k for k, bad in (("closure", r["closure"] > QC["closure"]), ("ptp_z", r["ptp_z"] > QC["ptp_z"]),
                                  ("stance_var", r["stance_var"] > QC["stance_var"]),
                                  ("top_body", r["top_min"] < QC["top_lo"] or r["top_max"] > QC["top_hi"])) if bad]
    return r, dz


def cycles_of_clip(kin, q, clip_id, *, min_s=2.0, rng=None):
    """v1 build_gait_bank rules on one clip q [T, 36] (levelled), returning candidate closed cycles with QC records.
    Walking = smoothed pelvis speed > 0.3 m/s, top_body > 1.22 m, both hands below 0.75 m, pelvis > 0.6 m; stretches
    >= min_s; within the first 4 s of a stretch: speed min >= .25, std <= .3 mean, heading ptp <= 30 deg, period from the
    left-hip-pitch autocorrelation in [0.7, 1.8] s, joint closure <= 0.08 rad."""
    f = kin.feats(q)
    v = np.gradient(q[:, :2], DT, axis=0)
    sp_all = np.linalg.norm(smooth(v, 25), axis=1)
    walk = (sp_all > 0.3) & (f["top_body"] > 1.22) & (f["hand_z"].max(1) < 0.75) & (q[:, 2] > 0.6)
    d = np.diff(np.r_[0, walk.astype(int), 0]); a_, b_ = np.where(d == 1)[0], np.where(d == -1)[0]
    out = []
    for a, b in zip(a_, b_):
        if (b - a) * DT < min_s:
            continue
        b = min(b, a + int(4.0 / DT))
        seg = q[a:b]
        p = seg[:, :2]; vv = smooth(np.gradient(p, DT, axis=0), 25); sp_ = np.linalg.norm(vv, axis=1)
        if sp_.min() < 0.25 or sp_.std() > 0.30 * sp_.mean():
            continue
        head = np.unwrap(np.arctan2(vv[:, 1], vv[:, 0]))
        if np.ptp(head) > np.deg2rad(30):
            continue
        hip = seg[:, 7]
        h = hip - hip.mean()
        ac = np.correlate(h, h, "full")[len(h) - 1:]
        lo, hi = int(0.7 / DT), min(int(1.8 / DT), len(h) - 2)
        if hi <= lo:
            continue
        P = lo + int(np.argmax(ac[lo:hi]))
        j0 = int(np.argmax(hip[:P]))
        if j0 + P >= len(seg):
            continue
        cyc = seg[j0:j0 + P + 1]
        if np.abs(cyc[-1, 7:] - cyc[0, 7:]).mean() > 0.08:
            continue
        qc, dz = cycle_qc(kin, cyc)
        hd = head[j0:j0 + P + 1]
        rot = qmul(qyaw(-hd), cyc[:, 3:7])
        stride = float(np.linalg.norm(cyc[-1, :2] - cyc[0, :2]))
        out.append(dict(joints=cyc[:-1, 7:].copy(), z=cyc[:-1, 2] + dz, rot=rot[:-1], stride=stride,
                        speed=stride / (P * DT), speed_path=path_speed(cyc), period=P * DT,
                        src=dict(clip=clip_id, frames=(int(a + j0), int(a + j0 + P))), qc=qc, passed=not qc["fail"]))
    return out


def clip_floor(kin, q, f=None):
    """C0 levelling offset of a clip: PHYS_FLOOR - p5 over frames of the lowest foot-proxy point."""
    f = kin.feats(q) if f is None else f
    return PHYS_FLOOR - float(np.percentile(f["foot_z"].min(1), 5))


def library_clips(split="train", min_speed=0.3, min_s=2.0):
    """Clip records of the local library in one take split (sha1 rule), outside the v1 exclusion list, mean path speed
    >= min_speed (a cheap pre-filter; the per-frame walking test is applied to the motion itself)."""
    out = []
    for s in SOURCES:
        for l in open(LIB / s / "clips.jsonl"):
            c = json.loads(l)
            if split is not None and split_of(take_of(c["clip_id"])) != split:
                continue
            if c["source"] == "omniretarget" or EXCLUDE.search(c["clip_id"]):
                continue
            if c["seconds"] < min_s or c["path_m"] / max(c["seconds"], 1e-3) < min_speed:
                continue
            c = dict(c); c["lib"] = str(LIB / s); c["take"] = take_of(c["clip_id"])
            out.append(c)
    return out


def load_clip(c):
    q = np.load(Path(c["lib"]) / f"qpos_{c['shard']:03d}.npy", mmap_mode="r")[c["start"]:c["start"] + c["frames"]]
    return np.asarray(q, dtype=np.float64)


# ----------------------------------------------------------------------------------------------------- cycle choice
def pick_cycle(bank, v, rng, exclude_take=None, k=5):
    """Random one of the k cycles whose path speed is nearest v (v1 rule, path speed instead of chord speed); cycles of
    the window's own take are never used."""
    idx = [i for i, c in enumerate(bank) if exclude_take is None or c.get("take") != exclude_take]
    sp_ = np.array([bank[i]["speed_path"] for i in idx])
    order = np.argsort(np.abs(sp_ - v))[:k]
    return bank[idx[int(rng.choice(order))]]


# ----------------------------------------------------------------------------------------------------- default path
def tangent(p, win=51, order=3):
    """Savitzky-Golay first derivative of a 2-D path p [T, 2] (m/s) and its heading (unwrapped)."""
    n = len(p)
    w = min(win, n - 1 if n % 2 == 0 else n)
    w = max(w if w % 2 == 1 else w - 1, order + 2 if (order + 2) % 2 == 1 else order + 3)
    d = savgol_filter(p, w, order, deriv=1, delta=DT, axis=0, mode="interp")
    return d, np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


def elastic_path(p, lam_bend, u0=None, uT=None):
    """Exact solution of the review's Fix-2 elastic path on the 50 Hz samples p [T, 2]:
        min_x 1/2 sum_t |x_t - p_t|^2 dt + lam_bend / 2 sum_t |(x_{t+1} - 2 x_t + x_{t-1}) / dt^2|^2 dt
        s.t. x_0 = p_0, x_{T-1} = p_{T-1}, cross(x_1 - x_0, u0) = 0, cross(x_{T-1} - x_{T-2}, uT) = 0,
             dot(x_1 - x_0, u0) >= 0 and dot(x_{T-1} - x_{T-2}, uT) >= 0 (checked; the tangent direction, not only its line).
    u0, uT default to the Savitzky-Golay tangents of p at the ends. Returns x [T, 2]."""
    p = np.asarray(p, dtype=np.float64)[:, :2]
    T = len(p)
    if u0 is None or uT is None:
        d, _ = tangent(p)
        u0 = d[0] if u0 is None else u0
        uT = d[-1] if uT is None else uT
    u0 = np.asarray(u0, float) / max(np.linalg.norm(u0), 1e-9); uT = np.asarray(uT, float) / max(np.linalg.norm(uT), 1e-9)
    n = 2 * T                                   # x interleaved (x0, y0, x1, y1, ...)
    # second-difference operator
    rows = T - 2
    i = np.arange(rows)
    D2 = sp.csr_matrix((np.r_[np.ones(rows), -2 * np.ones(rows), np.ones(rows)],
                        (np.r_[i, i, i], np.r_[i, i + 1, i + 2])), shape=(rows, T)) / DT ** 2
    D2 = sp.kron(D2, sp.eye(2), format="csr")
    H = DT * sp.eye(n) + lam_bend * DT * (D2.T @ D2)
    g = DT * p.reshape(-1)
    # equality constraints A x = b
    A = sp.lil_matrix((6, n)); b = np.zeros(6)
    A[0, 0] = 1; b[0] = p[0, 0]; A[1, 1] = 1; b[1] = p[0, 1]
    A[2, n - 2] = 1; b[2] = p[-1, 0]; A[3, n - 1] = 1; b[3] = p[-1, 1]
    # cross((x1 - x0), u0) = (x1x - x0x) u0y - (x1y - x0y) u0x = 0
    A[4, 2] = u0[1]; A[4, 0] = -u0[1]; A[4, 3] = -u0[0]; A[4, 1] = u0[0]
    A[5, n - 2] = uT[1]; A[5, n - 4] = -uT[1]; A[5, n - 1] = -uT[0]; A[5, n - 3] = uT[0]
    A = A.tocsr()
    K = sp.bmat([[H, A.T], [A, None]], format="csc")
    sol = spla.spsolve(K, np.r_[g, b])
    x = sol[:n].reshape(T, 2)
    return x


def arc_length(x):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]


class Curve:
    """Arc-length parameterised polyline (position and heading at arc length s)."""

    def __init__(self, x):
        self.x = np.asarray(x); self.s = arc_length(self.x)
        d = np.gradient(self.x, axis=0)
        self.h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))

    def at(self, s):
        s = np.clip(s, 0, self.s[-1])
        return np.stack([np.interp(s, self.s, self.x[:, 0]), np.interp(s, self.s, self.x[:, 1])], -1), np.interp(s, self.s, self.h)


def d_geo(M, cyc, pbar, phase0=0.):
    """D_geo(M) [T, 36]: the cycle walked along p̄* (arc-length station = running max of p̄*'s arc length up to t, so D
    passes every point of p̄* when M's smoothed progress does), heading = p̄* tangent. z not yet aligned."""
    T = len(M)
    C = Curve(pbar)
    sig = np.maximum.accumulate(C.s)                                # p̄* sampled at t: arc length up to t (monotone)
    P = len(cyc["joints"])
    u = (phase0 + (sig - sig[0]) / max(cyc["stride"], 1e-3)) % 1.0 * P
    i = np.floor(u).astype(int) % P; j = (i + 1) % P; f = (u - np.floor(u))[:, None]
    D = np.zeros((T, 36))
    xy, hd = C.at(sig)
    D[:, :2] = xy
    D[:, 2] = (1 - f[:, 0]) * cyc["z"][i] + f[:, 0] * cyc["z"][j]
    D[:, 7:] = (1 - f) * cyc["joints"][i] + f * cyc["joints"][j]
    qa, qb = cyc["rot"][i], cyc["rot"][j]
    qb = np.where((qa * qb).sum(-1, keepdims=True) < 0, -qb, qb)
    r = (1 - f) * qa + f * qb
    r = r / np.linalg.norm(r, axis=-1, keepdims=True)
    D[:, 3:7] = qmul(qyaw(hd), r)
    return D


def align_z(kin, D, M, fM=None):
    """Vertical alignment by the median stance-foot sole height (review Fix 1): D's median equals M's."""
    zm = float(np.median(kin.stance_sole(M, fM)))
    zd = float(np.median(kin.stance_sole(D)))
    D = D.copy(); D[:, 2] += zm - zd
    return D, zm - zd


def default_set(kin, M, bank, rng, *, lam_bend, take=None, fM=None):
    """Spec A for one window: v_path, the chosen cycle, p̄*, D_geo at 4 phases (z-aligned), D* = the phase whose leg
    joints match M best (mean |dq| over LEG joints)."""
    v = path_speed(M)
    cyc = pick_cycle(bank, v, rng, exclude_take=take)
    pbar = elastic_path(M[:, :2], lam_bend)
    Ds = []
    for ph in PHASES:
        D, _ = align_z(kin, d_geo(M, cyc, pbar, ph), M, fM)
        Ds.append(D)
    err = [float(np.abs(D[:, 7:19] - M[:, 7:19]).mean()) for D in Ds]
    return dict(v_path=v, cycle=cyc, pbar=pbar, Ds=Ds, k_star=int(np.argmin(err)))
