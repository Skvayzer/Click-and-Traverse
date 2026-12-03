"""One window end to end (docs/cos_pf_v2.md): A inputs -> B Q(M) -> C significance -> E J0 -> G Stage 1 -> H Stage 2
restarts (Variant 1) -> finalize (walls, sealing, distractors, 100 Hz verify + shrink) -> J explain / REJECT.
The solver never sees family labels or events.py windows."""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import cf, motion, sig, stage1, stage2, svgd
from .explain import explain
from .grid import Sweeper
from .kkt import KKT, Features, j0
from .kktterm import KKTTerm, stage1_quadratic

DT = 0.02
FSTEP = 2                                        # optimisation frames: 25 Hz
HP = dict(lam_bend=0.3, rho1_stage1=0.25, beta1=50., kkt=True, eta1=1.0, lam1=0.02, margin=0.05, active_rel=0.05, gamma_post=1.0,
          **stage2.HP2)


class Ctx:
    def __init__(self, geom=None, bank=None, null=None):
        from ..cos.features import FrameFeatures
        self.kin = motion.Kin(FrameFeatures(geom) if geom is not None else None)
        self.g = self.kin.g
        self.sw = Sweeper(self.g)
        self.feat = Features(self.g)
        self.bank = bank
        self.null = null
        arms = np.concatenate([np.concatenate([c["joints"][:, 15:22], c["joints"][:, 22:29]], 1) for c in bank], 0) \
            if bank else np.zeros((1, 14))
        self.neutral_arm = (arms[:, :7].mean(0), arms[:, 7:].mean(0))


# ------------------------------------------------------------------------------------------------ stage-1 -> inits
def comp_frame(comp, pbar, h):
    """Oriented initial box of a component: yaw = p̄* tangent at the nearest point, extents in (u, v, z)."""
    cen = comp["centers"]
    xy = cen[:, :2].mean(0)
    j = int(np.argmin(np.linalg.norm(pbar - xy, axis=1)))
    d = pbar[min(j + 1, len(pbar) - 1)] - pbar[max(j - 1, 0)]
    psi = math.atan2(d[1], d[0]) if np.linalg.norm(d) > 1e-6 else 0.
    cu, su = math.cos(psi), math.sin(psi)
    u = (cen[:, 0] - xy[0]) * cu + (cen[:, 1] - xy[1]) * su
    v = -(cen[:, 0] - xy[0]) * su + (cen[:, 1] - xy[1]) * cu
    uc, vc = 0.5 * (u.min() + u.max()), 0.5 * (v.min() + v.max())
    x, y = xy[0] + uc * cu - vc * su, xy[1] + uc * su + vc * cu
    return dict(x=float(x), y=float(y), psi=psi, hu=float(0.5 * np.ptp(u) + h / 2), hv=float(0.5 * np.ptp(v) + h / 2),
                zlo=float(cen[:, 2].min() - h / 2), zhi=float(cen[:, 2].max() + h / 2))


def local_body(geom, sw, M, fr, margin=0.05):
    """M's body around the component, in the component frame: lateral reach = max |v| of M's points with u within the
    component +- 0.4 m, + 0.12 m + margin (posts / legs of a slab spanning the corridor land outside it); top = the
    highest point of M inside the component's footprint column (|u| <= hu, |v| <= hv) over all frames, i.e. M passes
    under the component when top < its bottom."""
    w = sw.world(M)
    pts = torch.cat([w["centers"], w["endpoints"].reshape(len(M), -1, 3)], 1).reshape(-1, 3).numpy()
    cu, su = math.cos(fr["psi"]), math.sin(fr["psi"])
    du, dv = pts[:, 0] - fr["x"], pts[:, 1] - fr["y"]
    u = du * cu + dv * su; v = -du * su + dv * cu
    near = np.abs(u) <= fr["hu"] + 0.4
    col = (np.abs(u) <= fr["hu"]) & (np.abs(v) <= fr["hv"])
    reach = float(np.abs(v[near]).max() + 0.12 + margin) if near.any() else fr["hv"]
    top = float(pts[col, 2].max()) if col.any() else 0.
    return reach, top


def inits(geom, sw, M, comps, pbar, h, yaw_active, rng, gap_info=None):
    """Variant-1 restarts: topology assignments over the components (hybrid rule: overhead topologies for components
    whose bottom is above 0.4 m) and jitter."""
    frs = [comp_frame(c, pbar, h) for c in comps]
    for fr in frs:
        fr["reach"], fr["mtop"] = local_body(geom, sw, M, fr)
        fr["above"] = fr["zlo"] > fr["mtop"]                 # M passes under the component: a slab may span it

    def struct(fr, topo, jit=0., side=1.):
        s = dict(topo=topo, x=fr["x"], y=fr["y"], psi=fr["psi"], hu=fr["hu"] * (1 + jit), hv=fr["hv"] * (1 + jit))
        if topo == "grounded":
            s.update(z0=0., z1=fr["zhi"])
        else:
            hv = (max(fr["hv"], fr["reach"]) if fr["above"] else fr["hv"]) * (1 + jit)
            s.update(z0=max(fr["zlo"], 0.3), z1=max(fr["zhi"], fr["zlo"] + 0.06), hv=hv)
            if topo == "bridge":
                s["hu"] = min(s["hu"], 0.2)
            if topo == "cantilever":
                s.update(side=side, Lw=max(hv / 0.8, 0.5, s["hu"] + 0.05))
        return s

    def hybrid(topo, jit=0., side=1.):
        return [struct(fr, topo if fr["zlo"] > 0.4 else "grounded", jit, side) for fr in frs]

    R = [[struct(fr, "grounded") for fr in frs], [struct(fr, "grounded", 0.15) for fr in frs],
         hybrid("bridge"), hybrid("table"), hybrid("cantilever", 0., 1.), hybrid("cantilever", 0., -1.),
         hybrid("bridge", 0.15), hybrid("table", 0.15)]
    if yaw_active and gap_info is not None:
        R.append(gap_info)
    return R, frs


def gap_candidate(geom, sw, M, qyaw, pbar):
    """Symmetric two-wall gap around M's torso at the yaw-relaxed frames (review Fix 4.2), as two grounded walls."""
    fr_idx = np.where(qyaw["mask"].any(1))[0]
    if not len(fr_idx):
        return None
    w = sw.world(M[fr_idx])
    pts = torch.cat([w["centers"], w["endpoints"].reshape(len(fr_idx), -1, 3)], 1).numpy()   # [n, P, 3]
    pel = M[fr_idx, :2]
    j = np.clip(fr_idx, 1, len(pbar) - 2)
    d = pbar[j + 1] - pbar[j - 1]
    psi = float(np.arctan2(d[:, 1].mean(), d[:, 0].mean()))
    cu, su = math.cos(psi), math.sin(psi)
    rel = pts[..., :2] - pel[:, None]
    v = -rel[..., 0] * su + rel[..., 1] * cu
    half = float(np.abs(v).max()) + 0.05 + 0.03
    u = (pel[:, 0] - pel[0, 0]) * cu + (pel[:, 1] - pel[0, 1]) * su
    xc, yc = pel.mean(0)
    hu = float(0.5 * np.ptp(u) + 0.3)
    out = []
    for sg in (1., -1.):
        out.append(dict(topo="grounded", x=float(xc - sg * (half + 0.05) * su), y=float(yc + sg * (half + 0.05) * cu),
                        psi=psi, hu=hu, hv=0.05, z0=0., z1=1.6))
    return out


# ------------------------------------------------------------------------------------------------ pipeline
def _empty_map(restart, L):
    """MAP record of theta* = empty scene (spec J2b): a valid scene that blocks no counterfactual, c_bar = 0 -> REJECT."""
    return dict(restart=restart, boxes=[], L=L, topo=[], m_target=None, verify=None, nll_gain=0.,
                explain=dict(c_bar=0., c_bar_blocked=float("nan"), align=float("nan"), r2_kkt=0., explained=0,
                             reject=True, reject_reasons=["coverage", "empty_theta"]))


def run_window(ctx, M, wid, take=None, hp=HP, verbose=False, mode="map"):
    """mode "map": Variant 1 (spec H, 8 Adam restarts, PF-MAP = best verified restart); "svgd": Variant 2 (spec I,
    6 SVGD particles; rec["svgd"] = the distinct verified particles = PF-SVGD, rec["map"] = the best particle)."""
    t0 = time.time()
    g, sw, kin = ctx.g, ctx.sw, ctx.kin
    rng = np.random.default_rng(motion.seed_of(wid))
    rec = dict(window=wid, timing={})
    fM = kin.feats(M)
    floor = float(np.median(kin.stance_sole(M, fM)))
    ds = motion.default_set(kin, M, ctx.bank, rng, lam_bend=hp["lam_bend"], take=take, fM=fM)
    Dst = ds["Ds"][ds["k_star"]]
    rec.update(v_path=ds["v_path"], cycle=ds["cycle"]["src"], k_star=ds["k_star"], floor=floor)
    Q = cf.build(g, M, ds, neutral_arm=ctx.neutral_arm, floor=floor)
    rec["timing"]["Q"] = time.time() - t0
    rep, ex = sig.significance(g, sw, M, Q, ds, ctx.null, ctx.bank, margin=hp["margin"])
    rec["sig"] = rep
    rec["timing"]["sig"] = time.time() - t0
    Qsig = [q for q in Q if q["significant"]]
    if not Qsig:
        rec["outcome"] = "EMPTY"; rec["timing"]["total"] = time.time() - t0
        return rec, dict(Q=Q, ds=ds)
    frames = np.arange(0, len(M), FSTEP)
    J0s = {"M": j0(ctx.feat, M, Dst, hp["Q"], hp["tau_a"] ** 2 * hp["Q"])}
    for q in Qsig:
        J0s[q["name"]] = j0(ctx.feat, q["q"], Dst, hp["Q"], hp["tau_a"] ** 2 * hp["Q"])
    rec["J0"] = J0s
    # Stage 1
    grid, vox, clr, per_q = stage1.v_delta(g, sw, M, Qsig, margin=hp["margin"])
    rec["stage1"] = dict(n_vdelta=int(len(vox)))
    if not len(vox):
        rec["outcome"] = "FAIL"; rec["fail"] = "V_delta empty"; rec["timing"]["total"] = time.time() - t0
        return rec, dict(Q=Q, ds=ds)
    V = grid.center_of(vox)
    dt = FSTEP * DT
    wM = sw.world(M)
    a = np.stack([stage1.basis_phi(g, wM, frames, q["mask"], V, grid.h, hp["rho1_stage1"], dt)
                  - stage1.basis_phi(g, sw.world(q["q"]), frames, q["mask"], V, grid.h, hp["rho1_stage1"], dt)
                  for q in Qsig])
    delta = np.array([J0s["M"] - J0s[q["name"]] for q in Qsig])
    wq = np.array([q["weight"] for q in Qsig])
    nv = len(vox)
    kt = None
    if hp["kkt"]:
        # spec E / F2: stance-projected Euler-Lagrange residual at the optimisation frames
        kkt = KKT(g, ctx.feat, M, Dst, Q=hp["Q"], tau_a=hp["tau_a"], floor=floor, frames=frames)
        kt = KKTTerm(g, ctx.feat, kkt, wM)
        G = stage1.basis_force(g, stage1.feature_slots(ctx.feat), kkt.F, wM, frames, V, grid.h, hp["rho1_stage1"], dt)
        H, b, c0 = stage1_quadratic(kkt, G)
        rec["timing"]["kkt"] = time.time() - t0
    else:
        H = np.zeros((nv, nv)); b = np.zeros(nv); c0 = 1.0
    w, info = stage1.solve(a, delta, wq, H, b, c0, beta=hp["beta1"], eta=hp["eta1"] if hp["kkt"] else 0.,
                           lam1=hp["lam1"])
    if kt is not None:
        info["kkt_residual_w"] = float((w @ H @ w + 2 * b @ w + c0) / c0)
    comps = stage1.components(grid, vox, w, rel=hp["active_rel"])
    rec["stage1"].update(info, n_active=int((w > hp["active_rel"] * max(w.max(), 1e-12)).sum()),
                         components=[dict(n=len(c["voxels"]), weight=c["weight"]) for c in comps])
    rec["timing"]["stage1"] = time.time() - t0
    if not comps:
        # empty Stage 1 = theta* is the empty scene: REJECT (c_bar = 0), as for an all-off Stage 2 optimum (spec J2b;
        # review fix 3), not the geometric FAIL
        rec["map"] = _empty_map(None, None)
        rec["outcome"] = "REJECT"; rec["empty_stage1"] = True; rec["timing"]["total"] = time.time() - t0
        return rec, dict(Q=Q, ds=ds, w=w, grid=grid, vox=vox)
    yaw_active = any(q["type"] == "yaw" for q in Qsig)
    gap = gap_candidate(g, sw, M, next(q for q in Qsig if q["type"] == "yaw"), ds["pbar"]) if yaw_active else None
    R, frs = inits(g, sw, M, comps, ds["pbar"], grid.h, yaw_active, rng, gap)
    if mode == "svgd":
        # spec I: P = 6 particles, 3 grounded (plain, +15 %, -10 % or the yaw gap pair) + 3 overhead / hybrid
        shrunk = [dict(s_, hu=s_["hu"] * 0.9, hv=s_["hv"] * 0.9) for s_ in R[0]]
        R = [R[0], R[1], gap if (yaw_active and gap is not None) else shrunk, R[2], R[3], R[4]]
    sc = stage2.Scenes(R)
    # one clearance target per window, shared by every restart / particle (review fix 4: a per-restart draw lets the
    # MAP pick the easiest target)
    m_target = torch.full((len(R),), float(rng.uniform(hp["m_lo"], hp["m_hi"])), dtype=torch.float32)
    rec["m_target"] = float(m_target[0])
    # the window's room walls, drawn once (the per-window seed; restart 0's walls before this change) so that the
    # overlap barrier (structure / room-wall pairs) and finalize use the same walls for every restart
    walls = stage2.window_walls(g, M, Dst, np.random.default_rng(motion.seed_of(wid)))
    T_ = stage2.Terms(g, sw, M, ds["Ds"], Qsig, J0s, frames, dt, kkt=kt, walls=walls)
    if mode == "svgd":
        hist = svgd.run(sc, T_, hp, m_target, gamma_post=hp["gamma_post"], log=True)
    else:
        hist = stage2.optimize(sc, T_, hp, m_target, log=True)
    rec["timing"]["stage2"] = time.time() - t0
    with torch.no_grad():
        # ranking: L of the kept (binarised) boxes only - dropped structures add no barrier / phys cost (review fix 5);
        # the soft L at tau1 is kept for reference
        L_soft, _ = stage2.objective(sc, T_, hp, hp["rho1"], hp["tau1"], m_target, {"_cut": hp["rho1"] + hp["cull"]})
        L, parts = stage2.objective(stage2.kept(sc), T_, hp, hp["rho1"], 1e-3, m_target,
                                    {"_cut": hp["rho1"] + hp["cull"]})
    nll_empty = stage2.nll_boxes(T_, [], hp, hp["rho1"])["nll_fix4"]
    rec["nll_empty"] = nll_empty
    cands = []
    for r in range(sc.B):
        boxes = stage2.to_boxes(sc, r)
        if not boxes:
            cands.append(dict(restart=r, ok=False, reason="all structures off", L=float(L[r]), L_soft=float(L_soft[r]),
                              parts={k: (v[r].tolist() if v.dim() > 1 else float(v[r])) for k, v in parts.items()}))
            continue
        allb, fin = stage2.finalize(g, M, Dst, boxes, np.random.default_rng(motion.seed_of(wid) + r), float(m_target[r]),
                                    walls=walls)
        ok = fin["ok"]
        # R2_KKT and the final NLL see the structure boxes (main + supports), as the Stage-2 objective does; the masked
        # check and the alignment (explain.py) use the main elements only (Fix 1.2)
        r2f = (lambda bx: kt.r2_boxes([x for x in bx if x["role"] in ("main", "support")], hp["rho1"])[0]) \
            if kt is not None else None
        exr = explain(g, sw, M, Qsig, allb, hp["rho1"], kkt=r2f) if ok else None
        # parent condition Q1(a): the explanation is re-evaluated on the final (sealed / shrunk) boxes - NLL gain over
        # the empty scene and the per-counterfactual block test; a shrunk scene that no longer explains is rejected
        fmain = [b for b in allb if b["role"] in ("main", "support")]
        nf = stage2.nll_boxes(T_, fmain, hp, hp["rho1"])
        fin["nll_final"] = nf["nll_fix4"]; fin["nll_gain"] = nll_empty - nf["nll_fix4"]
        fin["explains"] = bool(fin["nll_gain"] > 0 and exr is not None and exr["explained"] > 0)
        if ok and fin["shrink"]["shrunk"] and not fin["explains"]:
            ok = False; fin["ok"] = False; fin["reason"] = "no longer explains after shrink"
        cands.append(dict(restart=r, ok=ok, L=float(L[r]), L_soft=float(L_soft[r]), m_target=float(m_target[r]),
                          boxes=allb, finalize=fin,
                          explain=exr, topo=[stage2.TOPO[int(t)] for t, v in zip(sc.topo[r], sc.valid[r]) if v],
                          parts={k: (v[r].tolist() if v.dim() > 1 else float(v[r])) for k, v in parts.items()}))
    rec["timing"]["finalize"] = time.time() - t0
    good = [c for c in cands if c["ok"]]
    # theta = empty (every structure switched off by its weight logit) is a point of the MAP domain: a valid scene that
    # blocks no counterfactual, so c_bar(empty) = 0 < c_min -> REJECT (spec J: REJECT is distinct from the geometric
    # FAIL). FAIL stays for "no verified non-empty scene and no empty optimum".
    empty = [c for c in cands if c.get("reason") == "all structures off"]
    rec["candidates"] = [{k: v for k, v in c.items() if k != "boxes"} for c in cands]
    rec["hist"] = hist
    best = None
    best_empty = min(empty, key=lambda c: c["L"]) if empty else None
    if best_empty is not None and (not good or best_empty["L"] < min(c["L"] for c in good)):
        rec["map"] = _empty_map(best_empty["restart"], best_empty["L"])
        rec["outcome"] = "REJECT"
    elif not good:
        rec["outcome"] = "FAIL"; rec["fail"] = "no verified restart"
    else:
        best = min(good, key=lambda c: c["L"])
        rec["map"] = dict(restart=best["restart"], boxes=best["boxes"], explain=best["explain"], L=best["L"],
                          topo=best["topo"], m_target=best["m_target"], verify=best["finalize"]["verify"],
                          nll_gain=best["finalize"]["nll_gain"])
        rec["outcome"] = "REJECT" if best["explain"]["reject"] else "OK"
    if mode == "svgd":
        dist = svgd.distinct(good)
        rec["svgd"] = dict(particles=sc.B, verified=len(good), distinct=len(dist),
                           scenes=[dict(particle=c["restart"], L=c["L"], topo=c["topo"], boxes=c["boxes"],
                                        reject=c["explain"]["reject"]) for c in dist])
    # parent condition Q1(b): per-window shrink log (MAP scene, and over all restarts)
    sh = [c["finalize"]["shrink"] for c in cands if "finalize" in c]
    rec["shrink"] = dict(
        map=({k: best["finalize"]["shrink"][k] for k in ("shrunk", "pre_violation", "shrink_total", "ok")} if best else None),
        restarts_shrunk=sum(x["shrunk"] for x in sh), restarts_verify_rejected=sum(not x["ok"] for x in sh),
        restarts_unexplained_after_shrink=sum(c["finalize"].get("reason") == "no longer explains after shrink"
                                              for c in cands if "finalize" in c),
        max_pre_violation=max((x["pre_violation"] or 0. for x in sh), default=0.))
    rec["timing"]["total"] = time.time() - t0
    return rec, dict(Q=Q, ds=ds, w=w, grid=grid, vox=vox, comps=comps, sc=sc, cands=cands, frs=frs)
