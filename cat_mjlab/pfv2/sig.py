"""Spec C: significance of counterfactuals (review Fix 3).

Tests (one per counterfactual type; phase-averaged types use the mean statistic over their 4 phases):
  D, blend60, blend80, upright, feet, yaw, lateral
      S_q(M) = mean over the top 0.3 s of frames of max_{v in inside_t} d_M(v), inside_t = 5 cm voxels whose centres
      lie inside q's relaxed part (its [T, S] mask) at frame t, d_M = exact signed distance to Swept(M)
  arm_L, arm_R
      per frame x_t = (z_hand - z_pelvis, y_hand in the torso frame); Mahalanobis distance to the walking-null mean /
      covariance of x (per side); statistic = mean over the top 0.3 s of frames
  p-values: empirical (1 + #null >= s) / (N + 1) below the null's 90th percentile, generalized-Pareto tail above it
  (peaks over threshold, fitted to the null exceedances); Holm-Bonferroni across all tested types at alpha = 0.05.
  Arms additionally require B_q (voxels inside q's arm, clear of M by >= m) to intersect the core occupancy: voxels
  clear of M occupied by >= 50 % of gait-bank neutral arm trajectories (64 cycles from distinct takes, each placed on
  M's torso with D*'s gait phase) at the frames of q's mask.
The walking null = these statistics on >= 200 straight TRAIN walk windows run through the same Q(M) construction.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import genpareto

from .grid import BodySDF, Sweeper, make_grid

H_SIG = 0.05
TOP_S = 0.3
ALPHA = 0.05
TAIL_Q = 0.90
ARM_TYPES = ("arm_L", "arm_R")
TYPES = ("D", "blend60", "blend80", "upright", "arm_L", "arm_R", "feet", "yaw", "lateral")


def top_mean(x, dt, top_s=TOP_S):
    k = max(1, int(round(top_s / dt)))
    x = np.sort(np.asarray(x))[::-1]
    return float(x[:k].mean()) if len(x) else 0.


def excursions(geom, sw, M, Q, wM=None, dt=0.02):
    """S_q for every member of Q, plus the grid / d_M / inside sets used (for B_q and figures)."""
    wM = sw.world(M) if wM is None else wM
    worlds = {q["name"]: sw.world(q["q"]) for q in Q}
    lo = np.minimum.reduce([wM["centers"].amin((0, 1)).numpy()] + [w["centers"].amin((0, 1)).numpy() for w in worlds.values()])
    hi = np.maximum.reduce([wM["centers"].amax((0, 1)).numpy()] + [w["centers"].amax((0, 1)).numpy() for w in worlds.values()])
    grid = make_grid(lo, hi, H_SIG, pad=0.3)
    occ = np.zeros(grid.n, bool)
    for q in Q:
        if q["mask"].any():
            occ |= sw.occupancy(grid, worlds[q["name"]], mask=q["mask"], within=0.0)
    cand = np.where(occ)[0]
    dM = np.full(grid.n, -1.0, dtype=np.float32)
    if len(cand):
        dM[cand] = BodySDF(geom, wM)(grid.center_of(cand))
    out = {}
    for q in Q:
        if not q["mask"].any():
            q["S_t"] = np.zeros(len(M)); q["S"] = 0.
            continue
        st = sw.frame_max(grid, worlds[q["name"]], q["mask"], dM)
        q["S_t"] = st; q["S"] = top_mean(st, dt)
    return dict(grid=grid, dM=dM, worlds=worlds)


def arm_features(geom, q):
    """[T, 2, 2]: per side (left, right) x_t = (z_hand - z_pelvis, lateral hand offset in the torso frame)."""
    qq = torch.as_tensor(q, dtype=torch.float32)
    world, xpos = geom.primitives(qq)
    _, xmat = geom.fk(qq)
    hands = world["centers"][:, geom.hand_shapes]                          # [T, 2, 3]
    pel = xpos[:, geom.body["pelvis"]]
    tor = geom.body["torso_link"]
    R = xmat[:, tor]
    rel = hands - xpos[:, tor][:, None]
    loc = torch.einsum("tji,tkj->tki", R, rel)                              # torso frame
    z = hands[..., 2] - pel[:, None, 2]
    y = loc[..., 1]
    return torch.stack([z, y], -1).numpy()


def mahalanobis(x, mu, icov):
    d = x - mu
    return np.sqrt(np.einsum("...i,ij,...j->...", d, icov, d).clip(min=0))


class Null:
    """Walking null: per-type statistic samples, arm feature moments, GPD tails."""

    def __init__(self, stats, arm_mu, arm_icov, meta=None):
        self.stats = {k: np.asarray(v, dtype=float) for k, v in stats.items()}
        self.arm_mu = np.asarray(arm_mu); self.arm_icov = np.asarray(arm_icov)
        self.meta = meta or {}
        self.tail = {}
        for k, v in self.stats.items():
            u = float(np.quantile(v, TAIL_Q))
            exc = v[v > u] - u
            if len(exc) >= 10 and np.ptp(exc) > 1e-9:
                c, _, scale = genpareto.fit(exc, floc=0.)
                self.tail[k] = (u, float(c), float(scale), float((v > u).mean()))

    def pvalue(self, typ, s):
        v = self.stats[typ]
        p_emp = (1 + (v >= s).sum()) / (len(v) + 1)
        if typ in self.tail and s > self.tail[typ][0]:
            u, c, scale, pu = self.tail[typ]
            return float(pu * genpareto.sf(s - u, c, loc=0., scale=scale)), float(p_emp)
        return float(p_emp), float(p_emp)

    def to_dict(self):
        return dict(stats={k: v.tolist() for k, v in self.stats.items()}, arm_mu=self.arm_mu.tolist(),
                    arm_icov=self.arm_icov.tolist(), meta=self.meta)

    @classmethod
    def from_dict(cls, d):
        return cls(d["stats"], d["arm_mu"], d["arm_icov"], d.get("meta"))


def type_stats(geom, M, Q, null=None, dt=0.02):
    """Window-level statistic per type: S (phase-mean for D / blends); arms: sustained Mahalanobis (needs null moments,
    else the raw features are returned for building the null)."""
    out = {}
    for typ in TYPES:
        if typ in ARM_TYPES:
            continue
        mem = [q for q in Q if q["type"] == typ]
        if mem:
            out[typ] = float(np.mean([q["S"] for q in mem]))
    x = arm_features(geom, M)
    out["_arm_x"] = x
    if null is not None:
        for side, typ in enumerate(ARM_TYPES):
            d = mahalanobis(x[:, side], null.arm_mu[side], null.arm_icov[side])
            out[typ] = top_mean(d, dt)
            out[f"_{typ}_d"] = d
    return out


def holm(pvals, alpha=ALPHA):
    """dict type -> p; returns dict type -> rejected (significant) under Holm-Bonferroni."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items); rej = {k: False for k in pvals}
    for i, (k, p) in enumerate(items):
        if p <= alpha / (m - i):
            rej[k] = True
        else:
            break
    return rej


def core_occupancy(geom, sw, grid, dM, M, q, bank, ds, margin, n_cycles=64, seed=0):
    """Core occupancy of neutral gait-bank arm trajectories (fraction of cycles occupying each voxel, at q's mask
    frames), restricted to voxels clear of M (d_M >= margin). Cycles from distinct takes; phase from D*'s schedule."""
    from .motion import Curve
    rng = np.random.default_rng(seed)
    takes = {}
    for c in bank:
        takes.setdefault(c.get("take"), c)
    cyc = list(takes.values())
    pick = [cyc[i] for i in rng.choice(len(cyc), min(n_cycles, len(cyc)), replace=False)]
    frames = np.where(q["mask"].any(1))[0]
    if not len(frames):
        return np.zeros(grid.n, bool), 0
    side = 0 if q["type"] == "arm_L" else 1
    idx = list(range(22, 29)) if side == 0 else list(range(29, 36))
    shapes = list(range(19, 27)) if side == 0 else list(range(27, 35))
    C = Curve(ds["pbar"]); sig = C.s
    ph0 = (0., .25, .5, .75)[ds["k_star"]]
    cnt = np.zeros(grid.n, np.int32)
    mask = np.zeros((len(frames), geom.n_shapes), bool); mask[:, shapes] = True
    for c in pick:
        P = len(c["joints"])
        u = (ph0 + (sig - sig[0]) / max(c["stride"], 1e-3)) % 1.0 * P
        i = np.floor(u).astype(int) % P
        qq = M[frames].copy(); qq[:, idx] = c["joints"][i[frames]][:, [j - 7 for j in idx]]
        occ = sw.occupancy(grid, sw.world(qq), mask=mask, within=0.0)
        cnt += occ
    core = (cnt >= 0.5 * len(pick)) & (dM >= margin)
    return core, len(pick)


def significance(geom, sw, M, Q, ds, null, bank, *, margin, alpha=ALPHA, dt=0.02, ex=None):
    """Runs the tests on window M; sets q['significant'] on every member; returns a report dict."""
    ex = excursions(geom, sw, M, Q, dt=dt) if ex is None else ex
    st = type_stats(geom, M, Q, null, dt)
    pv, pe = {}, {}
    for typ in TYPES:
        if typ in st and typ in null.stats:
            pv[typ], pe[typ] = null.pvalue(typ, st[typ])
    rej = holm(pv, alpha)
    rep = dict(stat={k: v for k, v in st.items() if not k.startswith("_")}, p=pv, p_emp=pe, holm=rej, core={})
    grid, dM = ex["grid"], ex["dM"]
    for q in Q:
        q["significant"] = bool(rej.get(q["type"], False))
        if q["type"] in ARM_TYPES and q["significant"]:
            inside = sw.occupancy(grid, ex["worlds"][q["name"]], mask=q["mask"], within=0.0)
            B = inside & (dM >= margin)
            core, n = core_occupancy(geom, sw, grid, dM, M, q, bank, ds, margin)
            hit = int((B & core).sum())
            rep["core"][q["type"]] = dict(B=int(B.sum()), core=int(core.sum()), overlap=hit, cycles=n)
            q["significant"] = hit > 0
    rep["significant"] = sorted({q["type"] for q in Q if q["significant"]})
    return rep, ex
