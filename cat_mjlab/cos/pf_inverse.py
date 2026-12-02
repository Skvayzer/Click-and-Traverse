"""Potential-field inverse obstacle placement (PF-IP), a prototype of Neon's "Variant 1 + regional counterfactuals"
(docs/cos_pf_inverse.md; artifacts lit-obstacle-fields/gemini_neon_potential_field_idea.md, Formulations 2/3, 1.3, 5.1, 6).

Idea: people move lazily unless something forces them. For a motion window M (G1 qpos [T, 36], 50 Hz, chord frame,
floor-levelled) build a set Q(M) of "lazier" counterfactual motions (the upright chord walk D(M), blends of D and M, and
single-region relaxations that undo one part of the manoeuvre while keeping the rest of M). Then find the fewest,
most plausible boxes such that every significant counterfactual hits a box while M stays >= 5 cm clear.

Pipeline (one window, CPU, a few seconds):
  1. inputs     M, the gait cycle of D(M) at 4 phases, D* = the phase whose legs match M best
  2. Q(M)       D phases, blends alpha in {0.5, 0.75}, relaxations (a) upright, (b) left arm, (c) right arm, (d) yaw,
                (e) feet, (f) lateral; each labelled with its region and deviation size dev(q) (m)
  3. V_delta    5 cm voxel grid; signed distance of each voxel to the swept body of M and of every q (25 Hz frames);
                B_q = voxels inside q (<= -1 cm), clear of M (>= margin + h/2) and within rho_loc of the parts of M that
                deviated (a static obstacle must be near where the human actually moved); A[q, v] = 1 for v in B_q
  4. field      sparse non-negative voxel weights w: min c.w + mu/2 |w|^2 s.t. A w >= 1 (every explainable q blocked),
                solved in its dual (one variable per counterfactual); Phi(x) = sum_v w_v phi(|x - v|),
                phi(u) = max(0, rho - u)^3 / 3; push on a body point = -grad Phi
  5. boxes      connected components of the active voxels -> yaw-only boxes (grounded, or overhead slab with posts),
                shrink until M is clear (exact proxy geometry), grow every face outward while M stays clear (walls and
                bars extend across the corridor), <= 3 main boxes, no overlaps, thickness >= 4 cm
  6. selection  EMPTY if no significant counterfactual; REJECT if most of the deviation cannot be explained by any static
                obstacle (unexplained-deviation score u > u_max); else the scene, verified at 100 Hz by synth.verify.

`evaluate_scene` scores any box set (old COS or new) on the same counterfactuals: validity (Eq. 1-3, plausibility),
regional block rate, proximity of the deviating part, push alignment of the box field.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .default_motion import default_motion, pick_cycle, qmul, qyaw, yaw_of_q
from .events import smooth
from .synth import Body, MARGIN, MIN_PEN, boxes_arrays, rotz, upsample, verify

DT = 0.02
H = 0.05                      # voxel size (m)
ZMAX = 2.10                   # grid top (m)
LEG = list(range(7, 19)); LEG_L = list(range(7, 13)); LEG_R = list(range(13, 19))
WAIST_YAW, WAIST_RP = 19, [20, 21]
ARM_L = list(range(22, 29)); ARM_R = list(range(29, 36))

# Hyper-parameters (tuned on the 60-window train tuning set only; values frozen in docs/cos_pf_inverse.md)
HP = dict(
    tau_dev=0.10,          # m, a body part that moves less than this from M is not part of the relaxed manoeuvre
    # m, significant only if q's relaxed part pokes >= this far out of M's swept body. Calibrated on the 16 tuning walks
    # (runs/tune2): max over walks + 1 cm, floor 8 cm (= margin 5 cm + penetration 3 cm, the physical minimum)
    e_min=dict(D=0.23, blend50=0.18, blend75=0.10, upright=0.13, arm_L=0.15, arm_R=0.15, yaw=0.15, feet=0.08,
               lateral=0.24),
    eps_in=0.01,           # m, voxel centre this deep inside q's relaxed part counts as blocking q
    d_allow=MARGIN + H / 2,  # m, voxel centre this far from M's swept body may hold an obstacle
    rho_loc=0.30,          # m, finite range of the repulsive potential: an explaining voxel lies within it of M's deviated parts
    rho=0.30,              # m, range of phi for the displayed field
    mu=0.20,               # elastic-net weight (spreads the field over equivalent voxels; mu -> 0 is the L1 set cover LP)
    lam_far=0.2,           # cost per 10 cm of distance from M beyond d_allow (tight obstacles preferred, Eq. 2 analogue)
    lam_float=2.0,         # extra cost of a voxel that can neither stand on the floor nor hang from above
    u_max=0.5,             # REJECT if more than this share of the significant deviation is unexplainable
    grow_max=0.60,         # m, max outward growth of a face during refinement
    max_boxes=3,
    min_thick=0.04,
    clear_target=MARGIN + 0.005,
    seed_reach=0.15,       # m, a box seed = conflict-blob voxels within this of the blob's strongest field voxel
    pen_block=MIN_PEN,     # m, a counterfactual is blocked if it penetrates a box by more than this
    max_yaw_relax=np.deg2rad(110),  # larger torso-vs-path angles (walking backwards) are not relaxed
    edge_support=False,    # POST-HOC variant (after the comparison): wall-panel support of slabs when posts fail
    arm_mode="median",     # arm relaxation target: the window's own joint-wise median arm ("median") or D*'s mean ("dmean")
)
# Body parts each counterfactual relaxes (proxy regions: 0 feet, 1 legs, 2 trunk, 3 head, 4 arms, 5 hands); only these
# parts, at the frames they moved (window edges excluded), may be blocked. Globals and `upright` use trunk + head: gait
# differences of feet and arms between two people are style, not avoidance; arms and feet have their own relaxations.
PART_REGIONS = dict(D=(2, 3), blend50=(2, 3), blend75=(2, 3), upright=(2, 3), yaw=(2, 3, 4, 5),
                    feet=(0, 1), lateral=(0, 1, 2, 3, 4, 5))
ARM_SHAPES = dict(arm_L=list(range(19, 27)), arm_R=list(range(27, 35)))
FOOT_SHAPES = ([5, 6, 7], [12, 13, 14])          # ankle pitch box, sole, upper foot (left, right)
SHANK, THIGH = (4, 11), (3, 10)                  # knee_link capsule (shank), hip_yaw_link capsule (thigh)
EDGE = 15                                        # frames (0.3 s) at each window end whose deviations do not count
Z_SWING = 0.10                                   # m above the window floor: normal swing-foot clearance
YAW_MIN = np.deg2rad(25)                         # torso turn-away from the path below this is not relaxed
REGIONS = ("upright", "arm_L", "arm_R", "yaw", "feet", "lateral")      # regional relaxations (a)-(f)
GLOBAL = ("D", "blend50", "blend75")


# ----------------------------------------------------------------------------------------------------------- helpers
def nlerp(qa, qb, a):
    qb = np.where((qa * qb).sum(-1, keepdims=True) < 0, -qb, qb)
    r = (1 - a) * qa + a * qb
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def path_heading(q, half=25, min_speed=0.15):
    """Heading of the pelvis path (displacement over +-0.5 s); held where the pelvis is slow."""
    p = q[:, :2]
    n = len(p)
    i0, i1 = np.clip(np.arange(n) - half, 0, n - 1), np.clip(np.arange(n) + half, 0, n - 1)
    d = p[i1] - p[i0]
    sp = np.linalg.norm(d, axis=1) / np.maximum((i1 - i0) * DT, DT)
    h = np.arctan2(d[:, 1], d[:, 0])
    ok = sp > min_speed
    if not ok.any():
        return np.zeros(n), ok
    idx = np.where(ok)[0]
    h = np.unwrap(h)
    hh = np.interp(np.arange(n), idx, h[idx])
    return hh, ok


def path_type(M):
    """Leave-and-return test of the root path in the chord frame: one-sided bulge, start / end headings near the chord."""
    y = smooth(M[:, 1].astype(np.float64), 25)
    dev = float(np.abs(y).max())
    one_sided = dev < 0.10 or (y.max() < 0.25 * dev) or (y.min() > -0.25 * dev)
    hd, ok = path_heading(M)
    n = len(M); k = min(30, n // 4)
    h0 = float(np.abs(wrap(np.median(hd[:k])))); h1 = float(np.abs(wrap(np.median(hd[-k:]))))
    L = float(np.linalg.norm(M[-1, :2] - M[0, :2]))
    valid = bool(one_sided and h0 < np.deg2rad(45) and h1 < np.deg2rad(45) and L >= 1.0)
    return dict(lat_dev=dev, one_sided=bool(one_sided), h0_deg=math.degrees(h0), h1_deg=math.degrees(h1), chord=L,
                leave_return=valid)


# --------------------------------------------------------------------------------------------------- counterfactuals
def foot_floor(geom, q):
    """p5 over frames of the lowest foot-proxy point (scripts/cos_clean.py rule)."""
    from .features import _extent
    w, _ = geom.primitives(torch.as_tensor(np.asarray(q), dtype=torch.float32))
    lo = _extent(w, geom.compiled)[0].numpy()
    return float(np.percentile(lo[:, FOOT_SHAPES[0] + FOOT_SHAPES[1], 2].min(1), 5))


def default_set(M, bank, rng, geom=None, phases=(0., .25, .5, .75)):
    """D(M) at 4 gait phases (same cycle), levelled to M's foot floor, and the index of D*, the phase whose leg joints
    match M best."""
    L = float(np.linalg.norm(M[-1, :2] - M[0, :2]))
    cyc = pick_cycle(bank, L / (len(M) * DT), rng)
    Ds = [default_motion(M, cyc, phase0=p) for p in phases]
    if geom is not None:
        fm = foot_floor(geom, M)
        for D in Ds:
            D[:, 2] += fm - foot_floor(geom, D)
    err = [float(np.abs(D[:, LEG] - M[:, LEG]).mean()) for D in Ds]
    return Ds, int(np.argmin(err)), cyc


def follow_path(D, M):
    """D re-routed along M's own root path (xy and path heading) instead of the chord: used when M's path is a turn or
    an S-curve (not a leave-and-return detour), so no wall is invented inside an ordinary turn."""
    Q = D.copy()
    Q[:, :2] = M[:, :2]
    hd, _ = path_heading(M)
    Q[:, 3:7] = qmul(qyaw(hd), D[:, 3:7])                      # D's rot is relative to its heading (0 in the chord frame)
    return Q


def lower_feet(geom, world, floor):
    """Translate each foot (and partly the shank / thigh) down by its lift above floor + Z_SWING."""
    from .features import _extent
    w = {k: v.clone() for k, v in world.items()}
    lo = _extent(world, geom.compiled)[0]
    for side in (0, 1):
        zb = lo[:, FOOT_SHAPES[side], 2].amin(1)
        lift = (zb - (floor + Z_SWING)).clamp_min(0)
        for shapes, f in ((FOOT_SHAPES[side], 1.0), ([SHANK[side]], 0.7), ([THIGH[side]], 0.3)):
            for s in shapes:
                w["centers"][:, s, 2] -= f * lift
                w["endpoints"][:, s, :, 2] -= f * lift[:, None]
    return w


class WorldBody(Body):
    """Body built from primitive poses directly (for geometric counterfactuals)."""

    def __init__(self, geom, world, pel):
        from .features import _extent
        self.g = geom; self.pel = np.asarray(pel); self.world = world
        lo, hi = _extent(world, geom.compiled)
        self.lo, self.hi = lo.numpy(), hi.numpy()
        self.region = geom.region_of_shape.numpy()


def body_of(geom, q):
    return WorldBody(geom, q["world"], q["q"][:, :3]) if q.get("geo") else Body(geom, q["q"])


def counterfactuals(M, Ds, k_star, ptype, arm_mode="median"):
    """Q(M): list of dict(name, region, kind, q [T, 36])."""
    D = Ds[k_star]
    lr = ptype["leave_return"]
    Dg = [d if lr else follow_path(d, M) for d in Ds]
    Dm = Dg[k_star]
    out = []
    for i, d in enumerate(Dg):
        out.append(dict(name=f"D{i}", region="D", kind="global", q=d))
    for a in (0.5, 0.75):
        q = M.copy()
        q[:, :3] = (1 - a) * Dm[:, :3] + a * M[:, :3]
        q[:, 3:7] = nlerp(Dm[:, 3:7], M[:, 3:7], a)
        q[:, 7:] = (1 - a) * Dm[:, 7:] + a * M[:, 7:]
        out.append(dict(name=f"blend{int(a * 100)}", region=f"blend{int(a * 100)}", kind="global", q=q))
    yM = yaw_of_q(M[:, 3:7]); yD = yaw_of_q(D[:, 3:7])
    # (a) upright: pelvis height, root tilt, waist roll/pitch and legs from D*, heading kept from M
    q = M.copy()
    q[:, 2] = D[:, 2]
    tilt = qmul(qyaw(-yD), D[:, 3:7])
    q[:, 3:7] = qmul(qyaw(yM), tilt)
    q[:, WAIST_RP] = D[:, WAIST_RP]; q[:, LEG] = D[:, LEG]
    out.append(dict(name="upright", region="upright", kind="regional", q=q))
    # (b), (c) one arm back to the person's own typical arm pose in this window (joint-wise median): arm-style differences
    # between two people (D's swing vs M's) cancel, only the time-local raise / tuck / reach is relaxed
    # arm_mode "dmean": the walking arm of D* instead, averaged over its gait cycle (static, hanging): a raise held for
    # most of the window would otherwise be its own median and never be relaxed
    for nm, idx in (("arm_L", ARM_L), ("arm_R", ARM_R)):
        ref = np.median(M[:, idx], axis=0) if arm_mode == "median" else D[:, idx].mean(0)
        q = M.copy(); q[:, idx] = ref[None]
        out.append(dict(name=nm, region=nm, kind="regional", q=q))
    # (d) torso / pelvis yaw back to the local path direction plus the person's own median torso-vs-path offset, only where
    # the turn-away exceeds YAW_MIN (heading estimates and torso sway below that are noise)
    hd, ok = path_heading(M)
    tor = yM + M[:, WAIST_YAW]
    off = wrap(tor - hd)
    med = float(np.median(off[ok])) if ok.any() else 0.
    dpsi = np.where(ok, -wrap(off - med), 0.)
    dpsi = np.where((np.abs(dpsi) >= YAW_MIN) & (np.abs(dpsi) <= HP["max_yaw_relax"]), dpsi, 0.)
    q = M.copy()
    q[:, 3:7] = qmul(qyaw(dpsi), M[:, 3:7])
    out.append(dict(name="yaw", region="yaw", kind="regional", q=q))
    # (e) feet: the swing foot lowered to normal clearance (geometric relaxation of M's proxy, applied in analyze)
    out.append(dict(name="feet", region="feet", kind="regional", q=M.copy(), geo="lower_feet"))
    # (f) lateral offset back to the chord (only for leave-and-return paths)
    if lr:
        q = M.copy(); q[:, 1] = D[:, 1]
        out.append(dict(name="lateral", region="lateral", kind="regional", q=q))
    return out


# ---------------------------------------------------------------------------------------------------- voxel sweeps
@dataclass
class Grid:
    origin: np.ndarray          # (x0, y0, 0)
    shape: tuple                # (nx, ny, nz)
    h: float = H

    @property
    def n(self):
        return int(np.prod(self.shape))

    def centers(self):
        ix, iy, iz = np.meshgrid(*[np.arange(s) for s in self.shape], indexing="ij")
        return self.origin + (np.stack([ix, iy, iz], -1) + 0.5) * self.h

    def center_of(self, flat):
        i = np.stack(np.unravel_index(flat, self.shape), -1)
        return self.origin + (i + 0.5) * self.h


def make_grid(lo, hi, pad=0.45):
    x0 = math.floor((lo[0] - pad) / H) * H; y0 = math.floor((lo[1] - pad) / H) * H
    nx = int(math.ceil((hi[0] + pad - x0) / H)); ny = int(math.ceil((hi[1] + pad - y0) / H))
    nz = int(round(ZMAX / H))
    return Grid(np.array([x0, y0, 0.]), (nx, ny, nz))


class Sweeper:
    """Band-limited signed distance from voxel centres to the swept proxy body (min over frames)."""

    def __init__(self, geom, band=0.35):
        self.g = geom; self.band = band
        c = geom.compiled
        self.kind = {}
        for k, idx in c["indices"].items():
            for s in idx.tolist():
                self.kind[s] = k
        self.radii = c["radii"].float(); self.half = c["half_sizes"].float()
        loc = c["local_endpoints"]
        self.reach = []                  # bounding radius of each primitive about its centre
        for s in range(geom.n_shapes):
            k = self.kind[s]
            if k == "box":
                self.reach.append(float(self.half[s].norm()))
            elif k == "capsule":
                self.reach.append(float((loc[s, 1] - loc[s, 0]).norm() / 2 + self.radii[s]))
            else:
                self.reach.append(float(self.radii[s]))
        self._stencil = {}

    def stencil(self, r):
        k = int(math.ceil(r / H)) + 1
        if k not in self._stencil:
            o = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
            o = o[np.linalg.norm(o, axis=1) * H <= r + H]
            self._stencil[k] = torch.as_tensor(o, dtype=torch.long)
        return self._stencil[k]

    def world(self, q):
        w, _ = self.g.primitives(torch.as_tensor(np.asarray(q), dtype=torch.float32))
        return w

    def sdf(self, grid, world, frames=None, mask=None, chunk=64, band=None):
        """[grid.n] min signed distance (band-clipped). mask [F, S] bool restricts the (frame, primitive) pairs."""
        band = self.band if band is None else band
        out = torch.full((grid.n,), band)
        cen = world["centers"]; rot = world["rotations"]; end = world["endpoints"]
        F = cen.shape[0]
        fr = torch.arange(F) if frames is None else torch.as_tensor(frames)
        org = torch.as_tensor(grid.origin, dtype=torch.float32)
        shp = torch.as_tensor(grid.shape)
        mul = torch.tensor([grid.shape[1] * grid.shape[2], grid.shape[2], 1])
        for s in range(self.g.n_shapes):
            st = self.stencil(self.reach[s] + band)
            fs = fr if mask is None else fr[torch.as_tensor(mask)[fr, s]]
            if not len(fs):
                continue
            for a in range(0, len(fs), chunk):
                f = fs[a:a + chunk]
                c = cen[f, s]                                                     # [n, 3]
                base = torch.floor((c - org) / H).long()                         # [n, 3]
                idx = base[:, None, :] + st[None]                                 # [n, K, 3]
                ok = ((idx >= 0) & (idx < shp)).all(-1)
                p = org + (idx.float() + 0.5) * H                                 # voxel centres
                k = self.kind[s]
                if k == "capsule":
                    e0, e1 = end[f, s, 0][:, None], end[f, s, 1][:, None]
                    d = e1 - e0
                    t = (((p - e0) * d).sum(-1) / (d * d).sum(-1).clamp_min(1e-9)).clamp(0, 1)
                    dist = (p - (e0 + t[..., None] * d)).norm(dim=-1) - self.radii[s]
                elif k == "sphere":
                    dist = (p - c[:, None]).norm(dim=-1) - self.radii[s]
                else:
                    u = torch.einsum("nji,nkj->nki", rot[f, s], p - c[:, None])
                    o = u.abs() - self.half[s]
                    dist = o.clamp_min(0).norm(dim=-1) + o.amax(-1).clamp_max(0)
                flat = (idx * mul).sum(-1)
                out.scatter_reduce_(0, flat[ok], dist[ok], reduce="amin")
        return out.clamp(max=band).numpy()


# --------------------------------------------------------------------------------------------------------- analysis
@dataclass
class Ctx:
    """Everything computed for one window (motions, bodies, grid, sweeps, counterfactuals)."""
    M: np.ndarray
    Ds: list
    k_star: int
    ptype: dict
    Q: list
    grid: Grid
    dM: np.ndarray
    sig: list = field(default_factory=list)
    info: dict = field(default_factory=dict)


def analyze(geom, sw, M, bank, rng, hp=HP, fstep=2):
    """Steps 1-3: counterfactuals, deviation sizes, sweeps, conflict sets B_q."""
    Ds, k_star, cyc = default_set(M, bank, rng, geom)
    pt = path_type(M)
    Q = counterfactuals(M, Ds, k_star, pt, hp.get("arm_mode", "median"))
    frames = np.arange(0, len(M), fstep)
    wM = sw.world(M)
    floor = foot_floor(geom, M)
    for q in Q:
        q["world"] = sw.world(q["q"])
        if q.get("geo") == "lower_feet":
            q["world"] = lower_feet(geom, q["world"], floor)
    lo = np.minimum.reduce([wM["centers"].amin((0, 1)).numpy()] + [q["world"]["centers"].amin((0, 1)).numpy() for q in Q])
    hi = np.maximum.reduce([wM["centers"].amax((0, 1)).numpy()] + [q["world"]["centers"].amax((0, 1)).numpy() for q in Q])
    grid = make_grid(lo, hi)
    dM = sw.sdf(grid, wM, frames)
    cz = grid.center_of(np.arange(grid.n))[:, 2]
    reg = geom.region_of_shape.numpy()
    for q in Q:
        key = q["region"] if q["region"] in PART_REGIONS or q["region"] in ARM_SHAPES else "D"
        part = np.zeros(geom.n_shapes, bool)
        if key in ARM_SHAPES:
            part[ARM_SHAPES[key]] = True
        else:
            part[np.isin(reg, PART_REGIONS[key])] = True
        disp = (q["world"]["centers"] - wM["centers"]).norm(dim=-1).numpy()       # [T, S]
        q["part"] = part
        q["dev"] = float(disp[:, part].max())
        q["dev_mask"] = (disp > hp["tau_dev"]) & part[None]
        q["dev_mask"][:EDGE] = False; q["dev_mask"][-EDGE:] = False
        q["dev"] = float((disp * q["dev_mask"]).max()) if q["dev_mask"].any() else float(disp[EDGE:-EDGE, part].max())
        e_min = hp["e_min"][key] if isinstance(hp["e_min"], dict) else hp["e_min"]
        if q["dev_mask"].any():
            dq = sw.sdf(grid, q["world"], frames, mask=q["dev_mask"], band=0.02)
            inside = dq <= -hp["eps_in"]
        else:
            inside = np.zeros(grid.n, bool)
        q["e"] = float(dM[inside].max()) if inside.any() else 0.
        q["significant"] = bool(q["dev"] >= hp["tau_dev"] and q["e"] >= e_min)
        if q["significant"]:
            # locality: within rho_loc of the parts of M that deviated, at the frames they deviated
            ddev = sw.sdf(grid, wM, frames, mask=q["dev_mask"])
            B = inside & (dM >= hp["d_allow"]) & (ddev <= hp["rho_loc"]) & (cz > 0.)
            q["B"] = np.where(B)[0]
            q["B_noloc"] = int((inside & (dM >= hp["d_allow"])).sum())
        else:
            q["B"] = np.zeros(0, int)
        q["dq_inside"] = np.where(inside & (dM >= hp["d_allow"]))[0]           # conflict volume of q (for figures)
    ctx = Ctx(M=M, Ds=Ds, k_star=k_star, ptype=pt, Q=Q, grid=grid, dM=dM)
    ctx.sig = [q for q in Q if q["significant"]]
    ctx.info = dict(cycle_src=list(map(int, cyc["src"])), k_star=k_star, path=pt)
    return ctx


def column_flags(grid, dM, d_allow):
    """groundable[v]: every voxel from the floor up to v is clear of M; hangable[v]: every voxel from v up to the top is."""
    ok = (dM >= d_allow).reshape(grid.shape)
    below = np.cumprod(ok, axis=2).astype(bool)
    above = np.cumprod(ok[:, :, ::-1], axis=2)[:, :, ::-1].astype(bool)
    return below.reshape(-1), above.reshape(-1)


# -------------------------------------------------------------------------------------------------- stage 1: field
def stage1(ctx, hp=HP):
    """Elastic-net weighted set cover over voxels, solved in the dual (one multiplier per counterfactual)."""
    from scipy.optimize import minimize
    E = [q for q in ctx.sig if len(q["B"])]
    if not E:
        return None
    C = np.unique(np.concatenate([q["B"] for q in E]))
    pos = {v: i for i, v in enumerate(C)}
    A = np.zeros((len(E), len(C)))
    for i, q in enumerate(E):
        A[i, [pos[v] for v in q["B"]]] = 1.
    gnd, hang = column_flags(ctx.grid, ctx.dM, hp["d_allow"])
    far = np.clip((ctx.dM[C] - hp["d_allow"]) / 0.10, 0, 3)
    cost = 1. + hp["lam_far"] * far + hp["lam_float"] * (~gnd[C] & ~hang[C])
    mu = hp["mu"]

    def negdual(lam):
        r = A.T @ lam - cost
        w = np.clip(r, 0, None) / mu
        g = lam.sum() - 0.5 * mu * (w * w).sum()
        grad = 1. - A @ w
        return -g, -grad
    res = minimize(negdual, np.full(len(E), 2.), jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(E),
                   options=dict(maxiter=500))
    lam = res.x
    w = np.clip(A.T @ lam - cost, 0, None) / mu
    cover = A @ w
    return dict(E=E, C=C, A=A, w=w, lam=lam, cost=cost, cover=cover, groundable=gnd[C], hangable=hang[C])


def phi(u, rho):
    return np.clip(rho - u, 0, None) ** 3 / 3.


def field_value(points, centers, w, rho=HP["rho"]):
    """Phi and -grad Phi at points [P, 3] from voxel sources (centers [V, 3], weights w [V])."""
    if len(centers) == 0:
        return np.zeros(len(points)), np.zeros((len(points), 3))
    d = points[:, None, :] - centers[None]
    r = np.linalg.norm(d, axis=-1).clip(1e-6)
    val = (w[None] * phi(r, rho)).sum(1)
    mag = w[None] * np.clip(rho - r, 0, None) ** 2               # -dphi/dr
    push = (mag[..., None] * d / r[..., None]).sum(1)
    return val, push


def box_sdf(points, boxes):
    """[P, B] signed distance of points to yaw boxes."""
    if not boxes:
        return np.full((len(points), 0), 10.)
    A = boxes_arrays(boxes)
    u = np.einsum("bji,pbj->pbi", A["box_rot"], points[:, None] - A["box_center"][None])
    o = np.abs(u) - A["box_half"][None]
    return np.linalg.norm(np.clip(o, 0, None), axis=-1) + np.clip(o.max(-1), None, 0)


def box_field(points, boxes, rho=HP["rho"], eps=1e-3):
    """Phi_box = sum_k phi(d_k(x)) and -grad Phi_box (central differences)."""
    if not boxes:
        return np.zeros(len(points)), np.zeros((len(points), 3))
    val = phi(box_sdf(points, boxes), rho).sum(1)
    g = np.zeros((len(points), 3))
    for k in range(3):
        e = np.zeros(3); e[k] = eps
        g[:, k] = (phi(box_sdf(points + e, boxes), rho).sum(1) - phi(box_sdf(points - e, boxes), rho).sum(1)) / (2 * eps)
    return val, -g


# --------------------------------------------------------------------------------------------------- stage 2: boxes
def components(grid, flat, w, thr):
    from scipy import ndimage
    act = np.zeros(grid.n, bool); act[flat[w > thr]] = True
    lab, n = ndimage.label(act.reshape(grid.shape), structure=np.ones((3, 3, 3)))
    lab = lab.reshape(-1)
    return [np.where(lab == i)[0] for i in range(1, n + 1)]


def _box(cx, cy, z0, z1, hx, hy, yaw, **kw):
    return dict(center=[float(cx), float(cy), float((z0 + z1) / 2)], half=[float(hx), float(hy), float((z1 - z0) / 2)],
                yaw=float(yaw), **kw)


def _faces(b):
    """Box as (yaw-frame) face coordinates [u0, u1, v0, v1, z0, z1] plus yaw."""
    c, h, yaw = np.asarray(b["center"]), np.asarray(b["half"]), b["yaw"]
    R = rotz(-yaw)
    u = R @ c
    return np.array([u[0] - h[0], u[0] + h[0], u[1] - h[1], u[1] + h[1], c[2] - h[2], c[2] + h[2]]), yaw


def _from_faces(f, yaw, **kw):
    uc, vc = (f[0] + f[1]) / 2, (f[2] + f[3]) / 2
    xy = rotz(yaw) @ np.array([uc, vc, 0.])
    return _box(xy[0], xy[1], f[4], f[5], (f[1] - f[0]) / 2, (f[3] - f[2]) / 2, yaw, **kw)


def _clear(body, boxes):
    if not boxes:
        return np.zeros(0)
    return body.sep(boxes)[0].min(0)


def refine_box(f, yaw, topo, MB, QB, others, hp=HP):
    """Shrink until M is clear by clear_target, then grow each face outward while M stays clear.
    f: faces [u0,u1,v0,v1,z0,z1]; topo 'ground' (z0 = 0 fixed) or 'over' (top thickness capped)."""
    movable = [0, 1, 2, 3, 5] if topo == "ground" else [0, 1, 2, 3, 4, 5]
    f = f.copy()
    tr = hp.get("_trace")              # optional list (videos / figures): records every shrink / grow step; no effect on f
    if tr is not None:
        tr.append(dict(yaw=float(yaw), topo=topo, shrink=[], grow=[], final=None))
    for _ in range(200):
        b = _from_faces(f, yaw, role="main")
        c = _clear(MB, [b])[0]
        if tr is not None:
            tr[-1]["shrink"].append((f.copy(), float(c)))
        if c >= hp["clear_target"]:
            break
        step = 0.03 if c < -0.05 else (0.015 if c < 0.02 else 0.005)
        cands = []
        for k in movable:
            g = f.copy(); g[k] += step if k % 2 == 0 else -step
            if g[1] - g[0] < hp["min_thick"] or g[3] - g[2] < hp["min_thick"] or g[5] - g[4] < hp["min_thick"]:
                continue
            cands.append((k, g))
        if not cands:
            return None
        bs = [_from_faces(g, yaw, role="main") for _, g in cands]
        cl = _clear(MB, bs)
        pen = np.zeros(len(bs))
        for qb in QB:
            pen += np.clip(-_clear(qb, bs), 0, 0.10)
        score = cl * 10 + pen                                     # clearance first, keep counterfactual penetration
        f = cands[int(np.argmax(score))][1]
    else:
        return None
    if _clear(MB, [_from_faces(f, yaw, role="main")])[0] < hp["clear_target"]:
        return None
    f0 = f.copy()
    caps = {5: (2.2 if topo == "ground" else None)}
    for k in movable:
        sgn = -1 if k % 2 == 0 else 1
        ext = np.arange(0.02, hp["grow_max"] + 1e-6, 0.02)
        gs = []
        for e in ext:
            g = f.copy(); g[k] = f0[k] + sgn * e
            if k == 5 and topo == "over" and g[5] - g[4] > 0.25:
                break
            if k == 5 and topo == "ground" and g[5] > caps[5]:
                break
            if k == 4 and g[4] < 0.0:
                break
            if max(g[1] - g[0], g[3] - g[2]) > 2.4:
                break
            gs.append(g)
        if not gs:
            continue
        bs = [_from_faces(g, yaw, role="main") for g in gs]
        okm = _clear(MB, bs) >= hp["clear_target"]
        if others:
            A = boxes_arrays(others); B = boxes_arrays(bs)
            from ..collision import box_box_separation
            T = lambda x: torch.as_tensor(x, dtype=torch.float32)
            s = box_box_separation(T(B["box_center"])[:, None], T(B["box_rot"])[:, None], T(B["box_half"])[:, None],
                                   T(A["box_center"])[None], T(A["box_rot"])[None], T(A["box_half"])[None]).numpy()
            okm &= s.min(1) >= 0.02
        bad = np.where(~okm)[0]
        n_ok = int(bad[0]) if len(bad) else len(gs)
        if n_ok:
            f = gs[n_ok - 1]
        if tr is not None:
            tr[-1]["grow"].append(f.copy())
    if tr is not None:
        tr[-1]["final"] = f.copy()
    return f


def posts_for(f, yaw, MB, others, hp=HP):
    """Supports of an overhead slab: 2 posts at the two ends of one horizontal axis (the slab is extended outward, up to
    1 m per end, until each post is clear of M), else 4 corner legs. Returns (faces, posts) or None."""
    r = 0.05

    def post(u, v, top):
        xy = rotz(yaw) @ np.array([u, v, 0.])
        return _box(xy[0], xy[1], 0., top, r, r, yaw, role="support", kind="post")

    for ax in ((0, 1), (2, 3)) if (f[1] - f[0]) >= (f[3] - f[2]) else ((2, 3), (0, 1)):
        g = f.copy(); ok = True
        for k in ax:
            sgn = -1 if k % 2 == 0 else 1
            done = False
            for e in np.arange(0., 1.01, 0.05):
                h = g.copy(); h[k] = f[k] + sgn * e
                if max(h[1] - h[0], h[3] - h[2]) > 3.0:
                    break
                if _clear(MB, [_from_faces(h, yaw, role="main")])[0] < hp["clear_target"]:
                    break
                if ax == (0, 1):
                    p = post(h[k] + sgn * r, (h[2] + h[3]) / 2, h[5])
                else:
                    p = post((h[0] + h[1]) / 2, h[k] + sgn * r, h[5])
                if _clear(MB, [p])[0] >= hp["clear_target"]:
                    g = h; done = True
                    break
            ok &= done
        if ok:
            if ax == (0, 1):
                ps = [post(g[0] - r, (g[2] + g[3]) / 2, g[5]), post(g[1] + r, (g[2] + g[3]) / 2, g[5])]
            else:
                ps = [post((g[0] + g[1]) / 2, g[2] - r, g[5]), post((g[0] + g[1]) / 2, g[3] + r, g[5])]
            if _clear(MB, ps).min() >= hp["clear_target"] and (not others or _no_overlap(ps + [_from_faces(g, yaw)], others)):
                return g, ps
    ps = [post(f[0] + r, f[2] + r, f[5]), post(f[0] + r, f[3] - r, f[5]), post(f[1] - r, f[2] + r, f[5]),
          post(f[1] - r, f[3] - r, f[5])]
    if _clear(MB, ps).min() >= hp["clear_target"]:
        return f, ps
    if hp.get("edge_support"):
        return edge_support(f, yaw, MB, others, hp)
    return None


def edge_support(f, yaw, MB, others, hp=HP):
    """POST-HOC variant (not pre-registered; HP edge_support=True): support an overhead slab from ONE edge with a wall
    panel (a shelf or beam fixed to a wall, a cantilever). For each edge, the slab is extended outward (<= 1 m) until
    a 5 cm panel from the floor to the slab's underside, spanning that edge, is clear of M. Returns (faces, [panel])."""
    t = 0.05
    for k in (0, 1, 2, 3):
        sgn = -1 if k % 2 == 0 else 1
        for e in np.arange(0., 1.01, 0.05):
            h = f.copy(); h[k] = f[k] + sgn * e
            if max(h[1] - h[0], h[3] - h[2]) > 3.0:
                break
            if _clear(MB, [_from_faces(h, yaw, role="main")])[0] < hp["clear_target"]:
                break
            g = h.copy()
            if k < 2:
                pf_ = np.array([h[k] - t if k == 0 else h[k], h[k] if k == 0 else h[k] + t, h[2], h[3], 0., h[4]])
            else:
                pf_ = np.array([h[0], h[1], h[k] - t if k == 2 else h[k], h[k] if k == 2 else h[k] + t, 0., h[4]])
            panel = _from_faces(pf_, yaw, role="support", kind="wall_support")
            if _clear(MB, [panel])[0] >= hp["clear_target"] and \
                    (not others or _no_overlap([panel, _from_faces(g, yaw)], others)):
                return g, [panel]
    return None


def _no_overlap(bs, others, gap=0.0):
    from ..collision import box_box_separation
    A = boxes_arrays(others); B = boxes_arrays(bs)
    T = lambda x: torch.as_tensor(x, dtype=torch.float32)
    s = box_box_separation(T(B["box_center"])[:, None], T(B["box_rot"])[:, None], T(B["box_half"])[:, None],
                           T(A["box_center"])[None], T(A["box_rot"])[None], T(A["box_half"])[None]).numpy()
    return bool(s.min() >= gap)


def fit_component(ctx, comp, s1, MB, QBs, others, hp=HP):
    """Candidate boxes (yaw x topology) for one component of active voxels; best by counterfactual penetration."""
    grid = ctx.grid
    P = grid.center_of(comp)
    gnd, hang = column_flags(grid, ctx.dM, hp["d_allow"])
    ys = []
    hd, _ = path_heading(ctx.M)
    # local path heading at the frame where M's pelvis is nearest to the component
    k = int(np.argmin(np.linalg.norm(ctx.M[:, None, :2] - P[None, :, :2], axis=-1).min(1)))
    for y in (0., float(wrap(hd[k]))):
        if not any(abs(wrap(y - z)) < np.deg2rad(10) for z in ys):
            ys.append(y)
    topos = []
    if gnd[comp].mean() >= 0.5:
        topos.append("ground")
    if hang[comp].mean() >= 0.5:
        topos.append("over")
    if not topos:
        topos = ["ground", "over"]
    best = None
    top = comp[0] if len(comp) == 1 else None
    for yaw in ys:
        u = (rotz(-yaw) @ P.T).T
        for topo in topos:
            seeds = [np.array([u[:, 0].min() - H / 2, u[:, 0].max() + H / 2, u[:, 1].min() - H / 2, u[:, 1].max() + H / 2,
                               P[:, 2].min() - H / 2, P[:, 2].max() + H / 2])]
            # fallback seed: a 4 cm cube at the voxel deepest in the conflict volume (farthest from M)
            j = int(np.argmax(ctx.dM[comp]))
            c0 = u[j]; z0 = P[j, 2]; hh = hp["min_thick"] / 2
            seeds.append(np.array([c0[0] - hh, c0[0] + hh, c0[1] - hh, c0[1] + hh, z0 - hh, z0 + hh]))
            for f in seeds:
                f = f.copy()
                if topo == "ground":
                    f[4] = 0.
                else:
                    f[5] = max(f[5], f[4] + hp["min_thick"])
                g = refine_box(f, yaw, topo, MB, QBs, others, hp)
                if g is None:
                    continue
                sup = []
                if topo == "over":
                    ps = posts_for(g, yaw, MB, others, hp)
                    if ps is None:
                        continue
                    g, sup = ps
                b = _from_faces(g, yaw, role="main", kind=("block" if topo == "ground" else "slab"))
                pen = np.array([max(0., -float(_clear(qb, [b])[0])) for qb in QBs])
                score = float((pen > hp["pen_block"]).sum()) + float(np.clip(pen, 0, 0.1).sum())
                if best is None or score > best[0]:
                    best = (score, b, sup, pen)
                break                                     # first seed that refines is kept for this yaw / topology
    return best


def stage2(ctx, s1, geom, hp=HP):
    """Boxes from conflict blobs: connected components of the candidate voxels C; a blob's importance is its field
    weight, it covers the counterfactuals its weighted voxels block; seed = blob voxels near its active field voxels."""
    from scipy.spatial import cKDTree
    MB = Body(geom, upsample(ctx.M))                     # fit against M at 100 Hz (the verification rate)
    E = s1["E"]
    QB = {q["name"]: body_of(geom, q) for q in E}
    w = s1["w"]; C = s1["C"]
    blobs = components(ctx.grid, C, np.ones(len(C)), 0.5)
    pos = {v: i for i, v in enumerate(C)}
    covs = []
    for c in blobs:
        ii = np.array([pos[v] for v in c])
        covs.append(s1["A"][:, ii] @ w[ii])
    covs = np.array(covs) if blobs else np.zeros((0, len(E)))
    best_blob = covs.argmax(0) if len(blobs) else []
    info = []
    for k, c in enumerate(blobs):
        ii = np.array([pos[v] for v in c])
        act = ii[w[ii] > 1e-6]
        if not len(act):
            continue
        # a blob explains the counterfactuals it covers well, and those it covers best among all blobs
        covers = [E[j]["name"] for j in range(len(E)) if covs[k, j] >= 0.3 or (best_blob[j] == k and covs[k, j] > 0.02)]
        jj = [j for j, q in enumerate(E) if q["name"] in covers]
        blocks = s1["A"][jj][:, ii].sum(0) > 0 if jj else np.zeros(len(ii), bool)
        # compact seed around the blob's strongest field voxel; the box grows outward from it during refinement
        top = C[ii[np.argmax(w[ii])]]
        P = ctx.grid.center_of(c)
        near = np.linalg.norm(P - ctx.grid.center_of(np.array([top]))[0], axis=1) <= hp["seed_reach"]
        seed = c[near & blocks]
        info.append(dict(comp=seed if len(seed) else np.array([top]), blob=c, weight=float(w[ii].sum()), covers=covers))
    info.sort(key=lambda x: -x["weight"])
    mains, sups, todo = [], [], set(q["name"] for q in E)
    for ci in info:
        if len(mains) >= hp["max_boxes"] or not todo:
            break
        if not (set(ci["covers"]) & todo):
            continue
        QBs = [QB[n] for n in ci["covers"]]
        best = fit_component(ctx, ci["comp"], s1, MB, QBs, mains + sups, hp)
        if best is None:
            ci["fit"] = "none"
            continue
        _, b, sup, pen = best
        b["explains"] = [n for n, p in zip(ci["covers"], pen) if p > hp["pen_block"]]
        ci["fit"] = b["explains"]
        if not b["explains"]:
            continue
        mains.append(b); sups += sup
        todo -= set(b["explains"])
    return mains, sups, info


# ------------------------------------------------------------------------------------------------------- generator
def generate(geom, sw, M, bank, rng, hp=HP):
    """Full PF-IP on one window. Returns dict(status EMPTY / REJECT / FAIL / SCENE, boxes, ctx, s1, ...)."""
    import time
    t0 = time.time()
    ctx = analyze(geom, sw, M, bank, rng, hp)
    sig = ctx.sig
    res = dict(ctx=ctx, s1=None, boxes=[], comps=[])
    tot = sum(q["dev"] for q in sig)
    un = [q for q in sig if not len(q["B"])]
    u = sum(q["dev"] for q in un) / tot if tot > 0 else 0.
    res["u"] = u
    res["sig"] = [q["name"] for q in sig]; res["unexplained"] = [q["name"] for q in un]
    if not sig:
        res["status"] = "EMPTY"
    elif u > hp["u_max"]:
        res["status"] = "REJECT"
    else:
        s1 = stage1(ctx, hp)
        res["s1"] = s1
        mains, sups, comps = stage2(ctx, s1, geom, hp)
        res["comps"] = comps
        expl = set(n for b in mains for n in b["explains"])
        res["u_final"] = sum(q["dev"] for q in sig if q["name"] not in expl) / tot
        if not mains or res["u_final"] > hp["u_max"]:
            res["status"] = "FAIL"                       # explainable in principle, but no plausible box set found
            res["boxes_partial"] = mains + sups
        else:
            res["boxes"] = mains + sups
            v = verify(geom, M, ctx.Ds[ctx.k_star], res["boxes"])
            res["verify"] = v
            res["status"] = "SCENE" if v["m_clear"] >= MARGIN else "FAIL"
    res["seconds"] = time.time() - t0
    return res


# ------------------------------------------------------------------------------------------------------ evaluation
def plausibility(boxes):
    """Per scene: every main box grounded or supported (another box under it touching), thickness, main-main overlaps."""
    from ..collision import box_box_separation
    main = [b for b in boxes if b.get("role") == "main"]
    others = [b for b in boxes if b.get("role") in ("main", "support")]
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    grounded_or_sup, thick = [], []
    for b in main:
        A = boxes_arrays([b])
        ext = (np.abs(A["box_rot"][0]) @ A["box_half"][0])
        bottom = b["center"][2] - ext[2]
        ok = bottom <= 0.02
        if not ok:
            for o in others:
                if o is b:
                    continue
                Ao = boxes_arrays([o])
                eo = np.abs(Ao["box_rot"][0]) @ Ao["box_half"][0]
                s = float(box_box_separation(T(A["box_center"]), T(A["box_rot"]), T(A["box_half"]),
                                             T(Ao["box_center"]), T(Ao["box_rot"]), T(Ao["box_half"]))[0])
                if s <= 0.01 and o["center"][2] - eo[2] <= 0.02 and o["center"][2] + eo[2] >= bottom - 0.02:
                    ok = True; break
                # wall-mounted shelf: a support / main wall touching the side and reaching the floor
        grounded_or_sup.append(bool(ok))
        thick.append(bool(2 * min(b["half"]) >= 0.04 - 1e-6))
    ov = 0
    for i in range(len(main)):
        for j in range(i + 1, len(main)):
            Ai, Aj = boxes_arrays([main[i]]), boxes_arrays([main[j]])
            s = float(box_box_separation(T(Ai["box_center"]), T(Ai["box_rot"]), T(Ai["box_half"]),
                                         T(Aj["box_center"]), T(Aj["box_rot"]), T(Aj["box_half"]))[0])
            ov += int(s < -0.01)
    return dict(n_main=len(main), supported=all(grounded_or_sup) if main else True, thick=all(thick) if main else True,
                overlaps=ov)


def raised_hand_info(geom, M):
    """Frames where a hand is raised (lowest hand-sphere point > 0.72 m) for >= 0.3 s, per hand."""
    from .features import _extent
    w, _ = geom.primitives(torch.as_tensor(M, dtype=torch.float32))
    lo, hi = _extent(w, geom.compiled)
    hz = lo[:, geom.hand_shapes, 2].numpy()                       # [T, 2]
    out = {}
    for s in range(2):
        up = hz[:, s] > 0.72
        if up.sum() >= 15:
            out[s] = np.where(up)[0]
    return out, hz


def evaluate_scene(geom, ctx, boxes, D_scene, MB=None, QB=None, hp=HP, full=True):
    """Metrics of one box set on one window (any generator). Obstacle boxes = main + support (no distractors / walls)."""
    obst = [b for b in boxes if b.get("role") in ("main", "support")]
    main = [b for b in boxes if b.get("role") == "main"]
    M = ctx.M
    out = dict(n_main=len(main))
    if not main:
        out.update(valid=False)
        return out
    MB = MB or Body(geom, M)
    v = verify(geom, M, D_scene, boxes)                            # Eq. 1 (all boxes) and Eq. 3 vs the scene's own D
    out.update(m_clear=v["m_clear"], eq1=v["m_clear"] >= MARGIN, d_main=v["d_main"], eq3=v["ok"], eq3_pen=v["ok_pen"])
    Dst = ctx.Ds[ctx.k_star]
    vd = Body(geom, Dst).sep(main)[0].min()
    out["eq3_pen_Dstar"] = bool(vd < -MIN_PEN)
    cm = MB.sep(main)[0].min(0)
    out["eq2"] = bool(cm.min() <= MARGIN + 0.20)
    out.update(plausibility(boxes))
    out["valid"] = bool(out["eq1"] and out["supported"] and out["thick"] and out["overlaps"] == 0)
    # regional block rate on the significant relaxations (and globals)
    QB = QB or {}
    blk = {}
    for q in ctx.sig:
        if q["name"] not in QB:
            QB[q["name"]] = body_of(geom, q)
        s = float(QB[q["name"]].sep(obst)[0].min())
        blk[q["name"]] = dict(region=q["region"], pen=-s, blocked=s < -hp["pen_block"], touched=s < 0, dev=q["dev"])
    out["block"] = blk
    # every relaxation that moves the body at all (dev >= tau_dev), significant or not: does the box set stop it?
    # (diagnostic for generators that were not fitted to these relaxations, e.g. old arms_raised vs the arm-down walk)
    ball = {}
    for q in ctx.Q:
        if q["dev"] < hp["tau_dev"]:
            continue
        if q["name"] not in QB:
            QB[q["name"]] = body_of(geom, q)
        s = float(QB[q["name"]].sep(obst)[0].min())
        ball[q["name"]] = dict(region=q["region"], pen=-s, blocked=s < -hp["pen_block"], sig=bool(q["significant"]),
                               dev=q["dev"], e=q["e"])
    out["block_any"] = ball
    # proximity of the most deviating part (largest-dev significant regional relaxation) to the nearest main box
    reg = [q for q in ctx.sig if q["kind"] == "regional"]
    if reg:
        q = max(reg, key=lambda x: x["dev"])
        mask = q["dev_mask"]                                       # [T, S]
        sep, _ = MB.sep(main)                                       # [T, B] (min over primitives)
        per = _per_shape_sep(geom, M, main)                         # [T, S]
        d = np.where(mask, per, np.inf)
        out["prox_region"] = q["region"]; out["prox"] = float(d.min()) if np.isfinite(d).any() else None
    ri, hz = raised_hand_info(geom, M)
    if ri:
        per = _per_shape_sep(geom, M, main)
        hs = geom.hand_shapes.numpy()
        dists = [float(per[f, hs[s]].min()) for s, f in ri.items()]
        out["hand_raised"] = True; out["hand_box"] = min(dists)
    # push alignment of the box field with M - q on deviating parts
    if full:
        out["align"] = push_alignment(geom, ctx, main, hp)
    return out


def _per_shape_sep(geom, M, boxes):
    v, _ = geom.separation(np.asarray(M, np.float32), boxes_arrays(boxes))
    return v.float().numpy()                                        # [T, S] min over boxes


def push_alignment(geom, ctx, main, hp=HP):
    """Weighted mean cosine between the box-field push -grad Phi_box at M's deviating primitive centres and the
    deviation direction (M - q), over significant regional relaxations; plus the share of deviating (frame, part) pairs
    that feel any push."""
    wM, _ = geom.primitives(torch.as_tensor(ctx.M, dtype=torch.float32))
    cM = wM["centers"].numpy()
    num = den = 0.; felt = tot = 0
    for q in ctx.sig:
        if q["kind"] != "regional":
            continue
        cq = q["world"]["centers"].numpy()
        t, s = np.where(q["dev_mask"])
        if not len(t):
            continue
        sel = np.arange(len(t))[:: max(1, len(t) // 400)]
        t, s = t[sel], s[sel]
        p = cM[t, s]; dv = p - cq[t, s]
        dvn = dv / np.linalg.norm(dv, axis=1, keepdims=True).clip(1e-6)
        _, push = box_field(p, main, hp["rho"])
        m = np.linalg.norm(push, axis=1)
        felt += int((m > 1e-9).sum()); tot += len(t)
        if (m > 1e-9).any():
            cos = (push * dvn).sum(1) / m.clip(1e-12)
            num += float((cos * m).sum()); den += float(m.sum())
    return dict(cos=(num / den) if den > 0 else None, felt=(felt / tot) if tot else None)
