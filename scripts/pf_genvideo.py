#!/usr/bin/env python3
"""One mp4 that animates how PF-inverse generates obstacles for a motion window, step by step (Russian captions).

  python scripts/pf_genvideo.py prep   --out WORK            # rerun PF (frozen HP) on the showcase windows, check boxes
  python scripts/pf_genvideo.py render --work WORK --mp4 OUT.mp4 [--stills DIR] [--jobs 10] [--only 0,57,...]

Per window: title card, then 7 stages on top of the moving body proxy:
  1 the human trajectory M (and the lazy chord walk D(M) as a light ghost)
  2 where M deviates from lazy walking (body parts heat-coloured by deviation, black deviation arrows, region rows)
  3 the significant lazy counterfactuals one by one (coloured ghosts); the 5 cm voxels they occupy outside M (+margin)
    light up and accumulate into V_delta (= the conflict sets B_q)
  4 the inverse field: sources (active voxels, size = weight), Phi slice, -grad Phi (green) next to M - q (black)
  5 boxes from the field: seed -> shrink until M clears it by 5 cm -> grow outward -> supports (posts / wall panel)
  6 check: M with the final boxes (min clearance readout), each lazy ghost replays and flashes where it is blocked
  7 the old COS scene of the same window (red dashed) and which ghosts it blocks
Views: a 3-D perspective panel (slow orbit), a side view (x-z) and a top view (x-y), a time bar with one row per region.

Everything is recomputed with cat_mjlab/cos/pf_inverse.py and the frozen HP (the duck window with the post-hoc
edge_support=True variant); `prep` checks that the recomputed boxes equal the frozen runs' boxes and reports mismatches.
The shrink / grow steps come from refine_box's optional trace (hp["_trace"], no effect on results). CPU only.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
NAT = Path.home() / "nat_data"
PF = NAT / "pfgen"

FPS = 25
WINDOWS = [
    dict(wid="phuma__humanml__013616__w0", run="compare", hp={},
         title="Окно 1 · поднятая рука (arms_raised)", does="Человек идёт и поднимает левую руку.", note="",
         az=55, el=24),
    dict(wid="gmr__CMU__122__122_01_stageii__w0", run="compare_posthoc_edge", hp=dict(edge_support=True),
         title="Окно 2 · пригибание (duck)", does="Человек пригибается на ходу, будто проходит под чем-то.",
         note="post-hoc fix, не замороженный прогон (там это окно FAIL: опоры не нашлись; здесь — опора-стенка, "
              "edge_support)", az=70, el=16),
    dict(wid="gmr__CMU__138__138_04_stageii__lv0", run="compare", hp={},
         title="Окно 3 · высокий шаг (high_step)", does="Человек высоко поднимает ногу, будто перешагивает.", note="",
         az=-60, el=22),
    dict(wid="gmr__CMU__54__54_21_stageii__pf1900", run="compare", hp={},
         title="Окно 4 · обход без события (no-event)", does="Человек обходит что-то по дуге: уходит на 64 см от прямой и "
         "возвращается.", note="старый COS здесь ничего не поставил", az=-60, el=32),
    dict(wid="gmr__BMLmovi__Subject_39_F_MoSh__Subject_39_F_2_stageii__pf100", run="compare", hp={},
         title="Окно 5 · ложное срабатывание (no-event)", does="Человек разворачивается: обычный поворот, без препятствия.",
         note="ложное срабатывание: обычный поворот → лишняя коробка", az=55, el=32),
    dict(wid="ember__KIT__314__walking_medium08_poses_100_jpos__ow50", run="compare", hp={},
         title="Окно 6 · прямая ходьба", does="Человек просто идёт прямо.", note="итог: EMPTY — коробки не нужны",
         short=True, az=-60, el=22),
]

REG_COL = dict(upright="#257de0", arm_L="#f47230", arm_R="#00b894", feet="#f2a600", yaw="#ee7fac", lateral="#6a4ce2",
               D="#8a8a8a", blend50="#a8a8a8", blend75="#c2c2c2")
ROWS = [("upright", "голова / корпус"), ("arm_L", "левая рука"), ("arm_R", "правая рука"), ("feet", "стопа"),
        ("yaw", "поворот корпуса"), ("lateral", "уход с прямой"), ("D", "вся походка D(M)")]
IF_TXT = dict(upright="если бы человек не пригибался (голова и корпус на обычной высоте)",
              arm_L="если бы человек не поднимал левую руку", arm_R="если бы человек не поднимал правую руку",
              feet="если бы человек не задирал ногу (обычная высота шага)", yaw="если бы человек не поворачивал корпус",
              lateral="если бы человек не уходил в сторону с прямой",
              D="если бы человек просто шёл по прямой обычной походкой",
              blend50="если бы манёвр был вдвое слабее", blend75="если бы манёвр был на четверть слабее")
REG_RU = dict(upright="голова/корпус выпрямлены", arm_L="левая рука опущена", arm_R="правая рука опущена",
              feet="стопа ниже", yaw="корпус не повёрнут", lateral="без ухода с прямой", D="ленивая ходьба D(M)",
              blend50="манёвр вдвое слабее", blend75="манёвр на 1/4 слабее")
OLD_COL = "#ec4647"
NEW_COL = "#191919"
PUSH_COL = "#006d2c"
TXT = "#191919"
TXT2 = "#666666"
BODY_RGB = (0.70, 0.70, 0.70)
OK_COL = "#1a9850"
BAD_COL = "#d73027"
GREY_FLASH = "#7a7a7a"


# ====================================================================================================== prep (torch)
def shape_sep(G, world, boxes):
    """[T, S] separation of every proxy primitive to the nearest of `boxes` (same maths as synth.Body.sep)."""
    import torch
    from cat_mjlab.collision import box_box_separation, capsule_box_separation, sphere_box_separation
    from cat_mjlab.cos.synth import boxes_arrays
    A = boxes_arrays(boxes)
    center, rot, half = (torch.as_tensor(A[k], dtype=torch.float32) for k in ("box_center", "box_rot", "box_half"))
    c = G.compiled
    n = len(world["centers"])
    sep = torch.empty((n, G.n_shapes, len(center)))
    ob = (center[None, None], rot[None, None], half[None, None])
    for kind, idx in c["indices"].items():
        if not len(idx):
            continue
        if kind == "box":
            s = box_box_separation(world["centers"][:, idx, None], world["rotations"][:, idx, None],
                                   c["half_sizes"][idx][None, :, None], *ob)
        elif kind == "capsule":
            e = world["endpoints"][:, idx]
            s = capsule_box_separation(e[:, :, None, 0], e[:, :, None, 1], c["radii"][idx][None, :, None], *ob)
        else:
            s = sphere_box_separation(world["centers"][:, idx, None], c["radii"][idx][None, :, None], *ob)
        sep[:, idx] = s
    return sep.min(2).values.numpy()


def np_world(w):
    return {k: w[k].numpy().astype(np.float32) for k in ("centers", "rotations", "endpoints")}


def boxes_equal(a, b, tol=1e-4):
    if len(a) != len(b):
        return False, f"{len(a)} vs {len(b)} boxes"
    worst = 0.
    for x, y in zip(a, b):
        if x.get("role") != y.get("role") or x.get("kind") != y.get("kind"):
            return False, f"role/kind {x.get('role')}/{x.get('kind')} vs {y.get('role')}/{y.get('kind')}"
        d = max(np.abs(np.subtract(x["center"], y["center"])).max(), np.abs(np.subtract(x["half"], y["half"])).max(),
                abs(x["yaw"] - y["yaw"]))
        worst = max(worst, float(d))
    return worst <= tol, f"max |diff| {worst:.2e} m"


def prep_window(spec, S, R):
    import torch
    import pf_viz as V
    from cat_mjlab.cos import pf_inverse as pf
    from cat_mjlab.cos.synth import Body, upsample
    G, SW, BANK = V.env()
    wid = spec["wid"]
    w, rec = S[wid], R[spec["run"]][wid]
    FITS = []
    orig = pf.fit_component

    def traced(ctx, comp, s1, MB, QBs, others, hp=pf.HP):
        cur = []
        hp["_trace"] = cur
        best = orig(ctx, comp, s1, MB, QBs, others, hp)
        hp["_trace"] = None
        FITS.append(dict(comp=np.array(comp), refines=cur, best=best, others=list(others), MB=MB))
        return best

    pf.fit_component = traced
    try:
        t0 = time.time()
        hp = dict(spec["hp"]); hp["_trace"] = None
        r = V.rerun(w, hp)
    finally:
        pf.fit_component = orig
    H = dict(pf.HP); H.update(spec["hp"])
    ctx = r["ctx"]
    M = ctx.M
    T = len(M)
    frozen = rec.get("pf_boxes") or []
    same, why = boxes_equal(r["boxes"] or [], frozen)
    check = dict(window=wid, run=spec["run"], status_frozen=rec["status"], status_now=r["status"], boxes_match=same,
                 detail=why, n_boxes=len(r["boxes"] or []), seconds=round(time.time() - t0, 1))
    print("check", json.dumps(check), flush=True)

    wM = G.primitives(torch.as_tensor(M, dtype=torch.float32))[0]
    D = dict(wid=wid, spec={k: v for k, v in spec.items() if k != "hp"}, family=w["family"], group=w["group"],
             status=r["status"], T=T, M=M.astype(np.float32), wM=np_world(wM), check=check)
    c = G.compiled
    kind = [""] * G.n_shapes
    for k, idx in c["indices"].items():
        for s in np.asarray(idx).tolist():
            kind[s] = k
    D["kind"] = kind; D["radii"] = c["radii"].numpy().astype(np.float32)
    D["half"] = c["half_sizes"].numpy().astype(np.float32); D["region"] = G.region_of_shape.numpy()
    grid = ctx.grid
    D["grid"] = dict(origin=grid.origin, shape=tuple(grid.shape), h=grid.h)
    D["msweep"] = np.where(ctx.dM <= 0)[0]
    # obstacles
    new = [b for b in (r["boxes"] or []) if b.get("role") in ("main", "support")]
    D["boxes_new"] = new
    old_scene, ob = None, None
    if rec.get("old"):
        ob = max(rec["old"], key=lambda o: sum(b["blocked"] for b in (o.get("block") or {}).values()))
        old_scene = V.load_old(ob["scene"])
    D["boxes_old"] = [b for b in (old_scene or {}).get("boxes", []) if b.get("role") in ("main", "support")]
    D["old_id"] = ob["scene"] if ob else None
    D["old_kinds"] = (ob or {}).get("kinds")
    D["old_block_rec"] = (ob or {}).get("block", {})
    D["new_block_rec"] = (rec.get("pf") or {}).get("block", {})
    # counterfactuals: every regional one + the D* phase + significant globals
    Dname = f"D{ctx.k_star}"
    qs = []
    for q in ctx.Q:
        if not (q["kind"] == "regional" or q["significant"] or q["name"] == Dname):
            continue
        qw = q["world"]
        disp = (qw["centers"] - wM["centers"]).norm(dim=-1).numpy()
        e = dict(name=q["name"], region=q["region"], kind=q["kind"], sig=bool(q["significant"]), dev=q["dev"], e=q["e"],
                 part=q["part"], dev_mask=q["dev_mask"], disp=disp.astype(np.float32), world=np_world(qw),
                 B=np.asarray(q.get("B", np.zeros(0, int))))
        if q["significant"] and len(e["B"]):
            # first frame (25 Hz, like the sweep) at which q's deviating parts contain each conflict voxel
            first = np.full(len(e["B"]), T, int)
            pos = np.full(grid.n, -1); pos[e["B"]] = np.arange(len(e["B"]))
            for t in range(0, T, 2):
                if not q["dev_mask"][t].any():
                    continue
                dq = SW.sdf(grid, qw, [t], mask=q["dev_mask"], band=0.02)
                i = pos[np.where(dq <= -H["eps_in"])[0]]
                i = i[i >= 0]
                first[i] = np.minimum(first[i], t)
            e["first"] = first
        if new:
            e["sep_new"] = shape_sep(G, qw, new).astype(np.float32)
        if D["boxes_old"]:
            e["sep_old"] = shape_sep(G, qw, D["boxes_old"]).astype(np.float32)
        qs.append(e)
    D["qs"] = qs
    D["Dname"] = Dname
    D["Dpel"] = ctx.Ds[ctx.k_star][:, :3].astype(np.float32)
    if new:
        D["sepM_new"] = shape_sep(G, wM, new).astype(np.float32)
    if D["boxes_old"]:
        D["sepM_old"] = shape_sep(G, wM, D["boxes_old"]).astype(np.float32)
    # field
    s1 = r["s1"]
    D["field"] = None
    if s1 is not None:
        act = s1["w"] > 1e-6
        src = grid.center_of(s1["C"][act]); wt = s1["w"][act]
        yc = float((src[:, 1] * wt).sum() / wt.sum()); zc = float((src[:, 2] * wt).sum() / wt.sum())
        F = dict(C=s1["C"], src=src.astype(np.float32), wt=wt.astype(np.float32), yc=yc, zc=zc,
                 E=[q["name"] for q in s1["E"]])
        F["side"] = V.field_slice(r, "side", yc); F["top"] = V.field_slice(r, "top", zc)
        # 3-D slice: vertical (x-z through the strongest sources) for vertical manoeuvres, horizontal otherwise
        main = max(ctx.sig, key=lambda q: (q["kind"] == "regional", q["e"]))
        F["plane"] = "xz" if main["region"] in ("upright", "feet", "arm_L", "arm_R") else "xy"
        g = grid
        x = np.arange(g.origin[0], g.origin[0] + g.shape[0] * g.h, 0.05)
        if F["plane"] == "xz":
            u = np.arange(0, 2.1, 0.05); X, U = np.meshgrid(x, u)
            P = np.stack([X.ravel(), np.full(X.size, yc), U.ravel()], -1)
        else:
            u = np.arange(g.origin[1], g.origin[1] + g.shape[1] * g.h, 0.05); X, U = np.meshgrid(x, u)
            P = np.stack([X.ravel(), U.ravel(), np.full(X.size, zc)], -1)
        val, _ = pf.field_value(P, src, wt)
        F["p3"] = (X.astype(np.float32), U.astype(np.float32), val.reshape(X.shape).astype(np.float32))
        # arrows at the frame of largest deviation of the main counterfactual
        qm = next(q for q in qs if q["name"] == main["name"])
        dm = qm["dev_mask"]
        dd = qm["disp"] * dm
        # frame where the field pushes hardest on the deviating parts (falls back to the largest deviation)
        tt, sss = np.where(dm)
        _, pu = pf.field_value(wM["centers"].numpy()[tt, sss], src, wt)
        ps = np.zeros((T, dm.shape[1])); ps[tt, sss] = np.linalg.norm(pu, axis=1) * dd[tt, sss]
        score = ps.sum(1)
        tp = int(np.argmax(score)) if score.max() > 0 else int(np.argmax(dd.max(1)))
        key = ps[tp] if score.max() > 0 else dd[tp]
        ss = [s for s in np.argsort(-key) if dm[tp, s] and key[s] > 0][:8]
        Pm = wM["centers"][tp, ss].numpy(); Pq = qm["world"]["centers"][tp, ss]
        _, PU = pf.field_value(Pm, src, wt)
        DV = Pm - Pq
        cos = (PU * DV).sum(1) / (np.linalg.norm(PU, axis=1) * np.linalg.norm(DV, axis=1)).clip(1e-9)
        F["arrows"] = dict(t=tp, P=Pm, DV=DV, PU=PU, cos=float(np.average(cos, weights=np.linalg.norm(PU, axis=1) + 1e-12)),
                           q=main["name"])
        D["field"] = F
    # boxes: shrink / grow trace of every main box
    fits = []
    mains = [b for b in (r["boxes"] or []) if b.get("role") == "main"]
    infos = r.get("comps") or []
    MB50 = Body(G, M)
    for b in mains:
        fit = next((f for f in FITS if f["best"] is not None and f["best"][1] is b), None)
        topo = "ground" if b.get("kind") == "block" else "over"
        fb, yaw = pf._faces(b)
        chosen = None
        for tr in fit["refines"]:
            if tr["final"] is None or abs(tr["yaw"] - yaw) > 1e-9 or tr["topo"] != topo:
                continue
            if topo == "ground":
                ok = np.abs(tr["final"] - fb).max() < 1e-6
                sup = []
            else:
                ps = pf.posts_for(tr["final"], yaw, fit["MB"], fit["others"], H)
                ok = ps is not None and np.abs(ps[0] - fb).max() < 1e-6
                sup = ps[1] if ps is not None else []
            if ok:
                chosen = (tr, sup); break
        if chosen is None:
            print("  trace not found for a main box of", wid, flush=True)
            continue
        tr, sup = chosen
        steps = [(f, c) for f, c in tr["shrink"]]
        sel = np.unique(np.linspace(0, len(steps) - 1, min(len(steps), 40)).round().astype(int))
        shrink = []
        for i in sel:
            f, c100 = steps[i]
            bx = pf._from_faces(f, yaw, role="main")
            v, sh = MB50.sep([bx])
            tc = int(np.argmin(v[:, 0]))
            shrink.append(dict(box=bx, clear=c100, t=tc, shape=int(sh[tc, 0])))
        grow = [pf._from_faces(f, yaw, role="main") for f in tr["grow"]]
        ci = next((c for c in infos if c.get("fit") is b.get("explains")), None)
        fits.append(dict(main=b, topo=topo, yaw=yaw, shrink=shrink, n_shrink=len(steps), grow=grow,
                         refined=pf._from_faces(tr["final"], yaw, role="main"), sup=sup,
                         blob=np.asarray(ci["blob"]) if ci else fit["comp"], seed=fit["comp"],
                         explains=b.get("explains", []), weight=ci["weight"] if ci else None))
    D["fits"] = fits
    D["partial"] = r.get("boxes_partial") or []
    return D, check


def cmd_prep(a):
    S = {json.loads(l)["window"]: json.loads(l) for l in open(PF / "sets/compare.jsonl")}
    R = {}
    for run in ("compare", "compare_posthoc_edge"):
        R[run] = {json.loads(l)["window"]: json.loads(l) for l in open(PF / f"runs/{run}/results.jsonl")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    checks = []
    for spec in WINDOWS:
        if S[spec["wid"]]["split"] == "test":
            raise SystemExit("test window")
        D, ck = prep_window(spec, S, R)
        checks.append(ck)
        pickle.dump(D, open(out / f"{spec['wid']}.pkl", "wb"))
    json.dump(checks, open(out / "checks.json", "w"), indent=1)
    print("prep done", out, flush=True)


# ====================================================================================== render (numpy + matplotlib)
MIN_PEN = 0.03                                    # synth.MIN_PEN: a ghost is BLOCKED if it penetrates a box deeper
CLEAR = 0.05                                      # synth.MARGIN: M must stay this far from every box
LIGHT = np.array([-0.35, -0.55, 0.76]); LIGHT = LIGHT / np.linalg.norm(LIGHT)
HEAT_LO, HEAT_HI = 0.10, 0.45
_BS = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
_BF = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
_BN = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]], float)
STAGES = {1: "Траектория человека", 2: "Где он отклонился от ленивой ходьбы", 3: "Ленивые версии", 4: "Поле",
          5: "Из поля — коробки", 6: "Проверка", 7: "Старый COS"}


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-9)


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def capsule_mesh(E0, E1, r, n=8):
    a = E1 - E0
    L = np.linalg.norm(a, axis=-1, keepdims=True)
    a = np.where(L > 1e-6, a / L.clip(1e-9), np.array([0, 0, 1.]))
    ref = np.where(np.abs(a[:, 2:3]) > 0.9, np.array([1., 0, 0]), np.array([0, 0, 1.]))
    u = _unit(np.cross(a, ref)); v = np.cross(a, u)
    ang = np.arange(n) * 2 * np.pi / n
    dirs = np.cos(ang)[None, :, None] * u[:, None] + np.sin(ang)[None, :, None] * v[:, None]
    R0 = E0[:, None] + r[:, None, None] * dirs; R1 = E1[:, None] + r[:, None, None] * dirs
    T0 = np.broadcast_to((E0 - 0.9 * r[:, None] * a)[:, None], R0.shape)
    T1 = np.broadcast_to((E1 + 0.9 * r[:, None] * a)[:, None], R1.shape)
    j = (np.arange(n) + 1) % n
    quads = np.stack([R0, R0[:, j], R1[:, j], R1], 2)
    tri0 = np.stack([T0, R0[:, j], R0, R0], 2)
    tri1 = np.stack([T1, R1, R1[:, j], R1[:, j]], 2)
    nq = _unit(dirs + dirs[:, j])
    P = np.concatenate([quads, tri0, tri1], 1).reshape(-1, 4, 3)
    N = np.concatenate([nq, _unit(nq - a[:, None]), _unit(nq + a[:, None])], 1).reshape(-1, 3)
    return P, N, np.repeat(np.arange(len(E0)), 3 * n)


def box_mesh(C, R, Hh):
    corners = C[:, None] + np.einsum("kij,kcj->kci", R, _BS[None] * Hh[:, None])
    P = corners[:, _BF]
    N = np.einsum("kij,fj->kfi", R, _BN)
    return P.reshape(-1, 4, 3), N.reshape(-1, 3), np.repeat(np.arange(len(C)), 6)


def obst_mesh(b):
    R = rotz(b.get("yaw", 0.))
    return box_mesh(np.asarray(b["center"], float)[None], R[None], np.asarray(b["half"], float)[None])


def body_mesh(D, world, t, shapes):
    """Shaded proxy mesh of primitives `shapes` at frame t: polys [P, 4, 3], normals [P, 3], owner shape [P]."""
    kinds = D["kind"]
    out = []
    for kd in ("capsule", "box", "sphere"):
        ss = np.array([s for s in shapes if kinds[s] == kd], int)
        if not len(ss):
            continue
        if kd == "capsule":
            e = world["endpoints"][t, ss]
            P, N, o = capsule_mesh(e[:, 0].astype(float), e[:, 1].astype(float), D["radii"][ss].astype(float))
        elif kd == "box":
            P, N, o = box_mesh(world["centers"][t, ss].astype(float), world["rotations"][t, ss].astype(float),
                               D["half"][ss].astype(float))
        else:
            c = world["centers"][t, ss].astype(float); r = D["radii"][ss].astype(float)
            dz = np.array([0, 0, 1.]) * (0.4 * r)[:, None]
            P, N, o = capsule_mesh(c - dz, c + dz, 0.92 * r)
        out.append((P, N, ss[o]))
    return (np.concatenate([x[0] for x in out]), np.concatenate([x[1] for x in out]),
            np.concatenate([x[2] for x in out]))


def shade(rgb, N, alpha):
    lam = 0.52 + 0.48 * np.clip(N @ LIGHT, 0, 1)
    rgba = np.empty((len(N), 4))
    rgba[:, :3] = np.clip(np.asarray(rgb).reshape(-1, 3) * lam[:, None], 0, 1)
    rgba[:, 3] = alpha
    return rgba


def heat_rgb(h):
    import matplotlib
    x = np.clip((h - HEAT_LO) / (HEAT_HI - HEAT_LO), 0, 1)
    return np.asarray(matplotlib.colormaps["YlOrRd"](0.28 + 0.72 * x))[..., :3]


def box_poly2(b, view):
    c, h, yaw = np.asarray(b["center"]), np.asarray(b["half"]), b.get("yaw", 0.)
    R = rotz(yaw)[:2, :2]
    corners = (R @ (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * h[:2]).T).T + c[:2]
    if view == "top":
        return corners
    x0, x1 = corners[:, 0].min(), corners[:, 0].max()
    return np.array([[x0, c[2] - h[2]], [x1, c[2] - h[2]], [x1, c[2] + h[2]], [x0, c[2] + h[2]]])


def hull2(P):
    from scipy.spatial import ConvexHull
    try:
        return P[ConvexHull(P).vertices]
    except Exception:
        return P


# ---------------------------------------------------------------------------------------------- per-window derived
def derive(D):
    """Things the planner and the renderer both need (cheap, numpy)."""
    D["spec"] = {k: v for k, v in next(w for w in WINDOWS if w["wid"] == D["wid"]).items() if k != "hp"}
    T = D["T"]; M = D["M"]
    qs = {q["name"]: q for q in D["qs"]}
    sig = [q for q in D["qs"] if q["sig"]]
    order = sorted(sig, key=lambda q: (q["kind"] != "regional", q["name"] != D["Dname"], q["name"] != "blend50", -q["e"]))
    W = dict(D=D, T=T, qs=qs, sig=order, shown=order[:3], extra=order[3:])
    # heat: deviation of each body part from its lazy (relaxed) version, over the regional relaxations (+ D if significant)
    heat = np.zeros((T, len(D["kind"])), np.float32)
    for q in D["qs"]:
        if q["kind"] == "regional" or (q["name"] == D["Dname"] and q["sig"]):
            heat = np.maximum(heat, q["disp"] * q["dev_mask"])
    W["heat"] = heat
    # time-bar rows
    rows = []
    for reg, lab in ROWS:
        q = qs.get(D["Dname"] if reg == "D" else reg)
        if q is None:
            continue
        on = q["dev_mask"].any(1)
        iv, a = [], None
        for t in range(T + 1):
            x = t < T and on[t]
            if x and a is None:
                a = t
            if not x and a is not None:
                iv.append((a, t)); a = None
        sig_ = q["sig"] or (reg == "D" and any(x["sig"] for x in D["qs"] if x["region"] == "D"))
        rows.append(dict(reg=reg, lab=lab, iv=iv, sig=bool(sig_), q=q["name"]))
    W["rows"] = rows
    # event segment and peak frame
    F = D["field"]
    tpk = F["arrows"]["t"] if F else int(np.argmax(heat.sum(1)))
    on = np.zeros(T, bool)
    for q in order:
        on |= q["dev_mask"].any(1)
    if on.any():
        a, b = int(np.where(on)[0].min()), int(np.where(on)[0].max())
    else:
        a, b = 15, T - 15
    L = 110
    if b - a > L:
        a = int(np.clip(tpk - L // 2, 0, T - L)); b = a + L
    W["seg"] = (a, b); W["tpk"] = tpk
    # view limits
    P = [M[:, :2]]
    for bb in D["boxes_new"] + D["boxes_old"]:
        P.append(box_poly2(bb, "top"))
    if F:
        P.append(F["src"][:, :2])
    P = np.concatenate(P)
    x0, x1 = P[:, 0].min() - 0.45, P[:, 0].max() + 0.45
    y0, y1 = P[:, 1].min() - 0.45, P[:, 1].max() + 0.45
    if x1 - x0 < 3.2:                                  # same body scale in every window's 3-D panel
        c = (x0 + x1) / 2; x0, x1 = c - 1.6, c + 1.6
    if y1 - y0 < 2.4:
        c = (y0 + y1) / 2; y0, y1 = c - 1.2, c + 1.2
    W["lim"] = (x0, x1, y0, y1)
    # 2-D panels (568 x 274 px, aspect 2.07): ranges that fill the panels at equal x / y scale
    asp = 2.07
    Pt = [M[:, :2] - 0.5, M[:, :2] + 0.5]
    for bb in D["boxes_new"] + D["boxes_old"]:
        Pt.append(box_poly2(bb, "top") - 0.15); Pt.append(box_poly2(bb, "top") + 0.15)
    Pt = np.concatenate(Pt)
    tx0, tx1, ty0, ty1 = Pt[:, 0].min(), Pt[:, 0].max(), Pt[:, 1].min(), Pt[:, 1].max()
    xs = max(tx1 - tx0, asp * 2.1)
    yr = max(ty1 - ty0, xs / asp)
    xt = max(xs, asp * yr)
    cx, cy = (tx0 + tx1) / 2, (ty0 + ty1) / 2
    W["lim2"] = dict(side=(cx - xs / 2, cx + xs / 2, 0, xs / asp), top=(cx - xt / 2, cx + xt / 2, cy - yr / 2, cy + yr / 2))
    # where M is closest to the final boxes
    if "sepM_new" in D:
        W["clearM"] = D["sepM_new"].min(1); W["clearS"] = D["sepM_new"].argmin(1)
    return W


# ------------------------------------------------------------------------------------------------------- planner
def plan(Ws):
    specs, marks = [], []

    def mark(wi, st):
        marks.append(dict(w=wi, stage=st, frame=len(specs)))

    def rep(n, **kw):
        for k in range(n):
            specs.append(dict(kw, k=k, n=n))

    specs_intro = 150
    marks.append(dict(w=-1, stage="intro", frame=0))
    rep(specs_intro, st="intro")
    for wi, W in enumerate(Ws):
        D = W["D"]; T = W["T"]; spec = D["spec"]
        short = spec.get("short")
        a, b = W["seg"]
        mark(wi, 0)
        rep(50 if short else 75, w=wi, st=0)
        # 1 trajectory at normal speed (the whole window)
        mark(wi, 1)
        fr = list(range(60, 190, 2)) if short else list(range(0, T, 2))
        for t in fr:
            specs.append(dict(w=wi, st=1, t=t, speed="×1"))
        # 2 deviation heat at half speed over the event segment
        mark(wi, 2)
        fr = list(range(70, 130)) if short else list(range(a, b))
        for t in fr:
            specs.append(dict(w=wi, st=2, t=t, speed="×0.5"))
        if short:
            mark(wi, 8)
            rep(40, w=wi, st=8, t=fr[-1])
            continue
        # 3 lazy versions one by one, voxels accumulate
        mark(wi, 3)
        done = []
        for q in W["shown"]:
            on = np.where(q["dev_mask"].any(1))[0]
            qa, qb = int(on.min()), int(on.max())
            stride = max(1, int(np.ceil((qb - qa) / 80)))
            for t in range(qa, qb + 1, stride):
                specs.append(dict(w=wi, st=3, t=t, ghost=q["name"], done=list(done), speed=f"×{0.5 * stride:g}"))
            for _ in range(10):
                specs.append(dict(w=wi, st=3, t=qb, ghost=q["name"], done=list(done), speed="пауза"))
            done.append(q["name"])
        rep(30, w=wi, st=3, t=W["tpk"], done=list(done), allvox=True, speed="пауза")
        # 4 field (frozen frame)
        mark(wi, 4)
        n4 = 112
        for k in range(n4):
            p = k / n4
            specs.append(dict(w=wi, st=4, t=W["tpk"], src=min(1, p / 0.3), phi=float(np.clip((p - 0.3) / 0.3, 0, 1)),
                              arr=float(np.clip((p - 0.62) / 0.25, 0, 1)), speed="пауза"))
        # 5 boxes from the field
        mark(wi, 5)
        for fi, fit in enumerate(D["fits"]):
            rep(15, w=wi, st=5, fit=fi, phase="blob", t=W["tpk"], speed="пауза")
            ns = len(fit["shrink"])
            per = max(1, int(round(50 / ns)))
            for i in range(ns):
                for _ in range(per):
                    specs.append(dict(w=wi, st=5, fit=fi, phase="shrink", i=i, t=fit["shrink"][i]["t"], speed="пауза"))
            for i in range(len(fit["grow"])):
                for _ in range(6):
                    specs.append(dict(w=wi, st=5, fit=fi, phase="grow", i=i, t=fit["shrink"][-1]["t"], speed="пауза"))
            if fit["sup"]:
                rep(25, w=wi, st=5, fit=fi, phase="sup", t=fit["shrink"][-1]["t"], speed="пауза")
            rep(12, w=wi, st=5, fit=fi, phase="done", t=fit["shrink"][-1]["t"], speed="пауза")
        # 6 check
        mark(wi, 6)
        tc = int(np.argmin(W["clearM"]))
        L = 80
        ca = int(np.clip(tc - L // 2, 0, T - L))
        for t in range(ca, ca + L):
            specs.append(dict(w=wi, st=6, t=t, phase="M", speed="×0.5"))
        for q in W["shown"]:
            tq = int(np.argmin(q["sep_new"].min(1)))
            for t in range(max(0, tq - 12), min(T, tq + 13)):
                specs.append(dict(w=wi, st=6, t=t, phase="ghost", ghost=q["name"], speed="×0.5"))
            for j in range(12):
                specs.append(dict(w=wi, st=6, t=tq, phase="ghost", ghost=q["name"], flash=j, speed="пауза"))
        if W["extra"]:
            rep(25, w=wi, st=6, t=W["tpk"], phase="extra", speed="пауза")
        # 7 old COS
        mark(wi, 7)
        if D["boxes_old"]:
            rep(15, w=wi, st=7, t=W["tpk"], phase="fade", speed="пауза")
            n = max(1, len(W["shown"]))
            for q in W["shown"]:
                tq = int(np.argmin(q["sep_old"].min(1)))
                rep(95 // n, w=wi, st=7, t=tq, phase="ghost", ghost=q["name"], speed="пауза")
        else:
            rep(70, w=wi, st=7, t=W["tpk"], phase="none", speed="пауза")
    return specs, marks


# --------------------------------------------------------------------------------------------------------- render
_W = None
_FIG = None


def _init(work):
    global _W, _FIG
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    _W = [derive(pickle.load(open(Path(work) / f"{s['wid']}.pkl", "rb"))) for s in WINDOWS]
    _FIG = plt.figure(figsize=(16, 9), dpi=100)


def wrap(s, n):
    import textwrap
    return "\n".join(textwrap.wrap(s, n))


def legend(fig, items, x=0.012, y=0.158):
    for k, (col, lab) in enumerate(items[::-1]):
        fig.text(x, y + k * 0.027, "■", color=col, fontsize=13, va="bottom")
        fig.text(x + 0.016, y + k * 0.027 + 0.002, lab, color=TXT, fontsize=10.5, va="bottom")


def card(fig, lines, sub=()):
    fig.text(0.06, 0.80, lines[0], fontsize=30, weight="bold", color=TXT, va="top")
    for k, l in enumerate(lines[1:]):
        fig.text(0.06, 0.68 - k * 0.075, l, fontsize=19, color=TXT, va="top")
    for k, (l, col) in enumerate(sub):
        fig.text(0.06, 0.36 - k * 0.055, l, fontsize=14, color=col, va="top")


def intro(fig):
    fig.text(0.05, 0.90, "Как препятствие генерируется для траектории", fontsize=30, weight="bold", color=TXT, va="top")
    L = ["Идея: если ничего не мешает, люди двигаются лениво — идут прямо, не пригибаются, не поднимают руки.",
         "Если человек сделал лишнее движение, значит, что-то его заставило. Генератор ищет такие коробки, которые",
         "   (1) не задевают настоящее движение человека (зазор не меньше 5 см) и",
         "   (2) мешают его «ленивым версиям» — тому же движению без этого манёвра.",
         "",
         "Этапы в каждом окне:  1 траектория  ·  2 где он отклонился  ·  3 ленивые версии  ·  4 поле  ·",
         "5 из поля — коробки  ·  6 проверка  ·  7 старый COS.  Окна: 5 с манёврами (одно — ложное срабатывание) + прямая ходьба."]
    for k, l in enumerate(L):
        fig.text(0.05, 0.78 - k * 0.052, l, fontsize=16, color=TXT, va="top")
    items = [("#7f7f7f", "человек (M)"), (REG_COL["upright"], "голова / корпус"), (REG_COL["arm_L"], "левая рука"),
             (REG_COL["arm_R"], "правая рука"), (REG_COL["feet"], "стопа"), (REG_COL["yaw"], "поворот корпуса"),
             (REG_COL["lateral"], "уход с прямой"), (REG_COL["D"], "ленивая ходьба D(M)"), (PUSH_COL, "поле Φ и его толчок −∇Φ"),
             (NEW_COL, "новые коробки"), (OLD_COL, "старый COS (пунктир)")]
    fig.text(0.05, 0.36, "Цвета:", fontsize=15, weight="bold", color=TXT, va="top")
    for k, (c, l) in enumerate(items):
        x = 0.05 + (k % 4) * 0.23; y = 0.31 - (k // 4) * 0.05
        fig.text(x, y, "■", color=c, fontsize=20, va="top"); fig.text(x + 0.022, y - 0.004, l, fontsize=14, color=TXT, va="top")
    fig.text(0.05, 0.08, "Все этапы пересчитаны тем же кодом и с теми же замороженными параметрами, что и сравнение; "
             "итоговые коробки совпадают с замороженным прогоном.", fontsize=12, color=TXT2)


class Draw:
    """One content frame: 3-D panel + side + top views + time bar, built from a spec dict."""

    def __init__(self, fig, W, sp):
        self.fig, self.W, self.sp, self.D = fig, W, sp, W["D"]
        self.polys = []                                   # (P [n,4,3], facecolors [n,4], edgecolors [n,4], lw, ls)
        self.p2 = {"side": [], "top": []}                 # (list of 2-D polys, fc, ec, lw, ls, z)
        self.vox = []                                     # (flat idx, colour, alpha)
        self.arrows = []                                  # (P [n,3], V [n,3], colour)
        self.labels = []                                  # (xyz, text, colour)

    # ----------------------------------------------------------------------------------------- scene builders
    def body(self, world, t, shapes, rgb, alpha, z2=5, edge2=None):
        P, N, own = body_mesh(self.D, world, t, shapes)
        cols = rgb[own] if np.ndim(rgb) == 2 and len(rgb) == len(self.D["kind"]) else np.broadcast_to(rgb, (len(own), 3))
        fc = shade(cols, N, alpha)
        self.polys.append((P, fc, fc.copy(), 0.25, "solid"))
        for view, (i, j) in (("side", (0, 2)), ("top", (0, 1))):
            hs, fcs = [], []
            for s in np.unique(own):
                hs.append(hull2(P[own == s].reshape(-1, 3)[:, [i, j]]))
                fcs.append(np.r_[cols[own == s][0], min(1., alpha * 0.85)])
            self.p2[view].append((hs, fcs, edge2 or "none", 0.9, "solid", z2))

    def obst(self, boxes, col, alpha_f, lw=1.6, ls="solid", z2=6):
        for b in boxes:
            P, N, _ = obst_mesh(b)
            fc = shade(np.array([1., 1., 1.]) * 0.70 + 0.30 * np.array(_rgb(col)), N, alpha_f * 0.75)
            ec = np.tile(np.r_[_rgb(col), 1.0 if alpha_f > 0 else 0], (len(P), 1))
            ec[:, 3] = min(1, alpha_f * 6)
            w = lw if b.get("role") == "main" else lw * 0.7
            self.polys.append((P, fc, ec, w, ls))
            for view in ("side", "top"):
                self.p2[view].append(([box_poly2(b, view)], [np.r_[_rgb(col), alpha_f * 0.6]], col, w, ls, z2))

    # ----------------------------------------------------------------------------------------------- output
    def render(self):
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        from matplotlib.collections import PolyCollection
        fig, W, D, sp = self.fig, self.W, self.D, self.sp
        x0, x1, y0, y1 = W["lim"]
        spec = D["spec"]
        ax = fig.add_axes([0.0, 0.125, 0.615, 0.77], projection="3d")
        ax.set_axis_off(); ax.computed_zorder = False
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(0, 2.1)
        ax.set_box_aspect((x1 - x0, y1 - y0, 2.1), zoom=spec.get("zoom", 1.6))
        gi = sp.get("gi", 0)
        ax.view_init(elev=spec.get("el", 22), azim=spec.get("az", -60) + 11 * np.sin(2 * np.pi * gi / (FPS * 24)))
        ax.set_proj_type("persp", focal_length=2.4)
        # floor grid, chord, paths
        for x in np.arange(np.ceil(x0 * 2) / 2, x1, 0.5):
            ax.plot([x, x], [y0, y1], [0, 0], color="#e4e4e4", lw=0.7, zorder=0)
        for y in np.arange(np.ceil(y0 * 2) / 2, y1, 0.5):
            ax.plot([x0, x1], [y, y], [0, 0], color="#e4e4e4", lw=0.7, zorder=0)
        M = D["M"]
        ax.plot([M[0, 0], M[-1, 0]], [M[0, 1], M[-1, 1]], [0, 0], color="#4d4d4d", lw=1.3, ls=(0, (5, 4)), zorder=0)
        ax.plot(M[:, 0], M[:, 1], np.zeros(len(M)), color="#9a9a9a", lw=1.0, zorder=0)
        if sp["st"] == 1:
            t = sp["t"]
            ax.plot(M[:t + 1, 0], M[:t + 1, 1], np.zeros(t + 1), color="#191919", lw=2.2, zorder=0)
            Dp = D["Dpel"]
            ax.plot(Dp[:, 0], Dp[:, 1], np.zeros(len(Dp)), color=REG_COL["D"], lw=1.2, ls=(0, (2, 2)), zorder=0)
        # voxels (scatter cubes)
        h = D["grid"]["h"]; org = np.asarray(D["grid"]["origin"]); shp = D["grid"]["shape"]
        ppm = self._ppm(ax)
        for flat, col, al in self.vox:
            if not len(flat):
                continue
            ii = np.stack(np.unravel_index(flat, shp), -1)
            P = org + (ii + 0.5) * h
            ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=(0.05 * ppm * 0.72 * 0.95) ** 2, marker="s", c=[_rgb(col) + (al,)],
                       edgecolors="none", depthshade=False, zorder=1)
        if sp.get("_src") is not None:
            P, S, c = sp["_src"]
            ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=S, c=c, edgecolors="white", linewidths=0.4, depthshade=False, zorder=1.5)
        if self.polys:
            P = np.concatenate([p[0] for p in self.polys])
            fc = np.concatenate([p[1] for p in self.polys]); ec = np.concatenate([p[2] for p in self.polys])
            lw = np.concatenate([np.full(len(p[0]), p[3]) for p in self.polys])
            ls = sum([[p[4]] * len(p[0]) for p in self.polys], [])
            col = Poly3DCollection(P, facecolors=fc, edgecolors=ec, linewidths=lw, linestyles=ls, zorder=2)
            ax.add_collection3d(col)
        for P, V, c in self.arrows:
            ax.quiver(P[:, 0], P[:, 1], P[:, 2], V[:, 0], V[:, 1], V[:, 2], color=c, linewidth=2.2,
                      arrow_length_ratio=0.28, zorder=4)
        for xyz, txt, c in self.labels:
            ax.text(*xyz, txt, color=c, fontsize=12, weight="bold", zorder=6,
                    bbox=dict(fc="white", ec=c, alpha=0.85, boxstyle="round,pad=0.25"))
        # 2-D views
        for view, rect in (("side", [0.635, 0.545, 0.355, 0.305]), ("top", [0.635, 0.165, 0.355, 0.305])):
            a2 = fig.add_axes(rect)
            i, j = (0, 1) if view == "top" else (0, 2)
            if sp.get("_phi2") and view in sp["_phi2"]:
                X, Y, Fv, al = sp["_phi2"][view]
                if Fv.max() > 0 and al > 0:
                    a2.contourf(X, Y, Fv, levels=np.linspace(Fv.max() * 0.03, Fv.max(), 8), cmap="Greens", alpha=0.6 * al,
                                zorder=1)
            ext = [org[0], org[0] + shp[0] * h, org[1], org[1] + shp[1] * h] if view == "top" else \
                [org[0], org[0] + shp[0] * h, 0, shp[2] * h]
            for flat, col, al in [(D["msweep"], "#b5b5b5", 0.20)] + self.vox:
                if not len(flat):
                    continue
                img = np.zeros(int(np.prod(shp)), bool); img[flat] = True
                img = img.reshape(shp)
                im = (img.any(2) if view == "top" else img.any(1)).T
                rgba = np.zeros(im.shape + (4,)); rgba[..., :3] = _rgb(col); rgba[..., 3] = im * al
                a2.imshow(rgba, origin="lower", extent=ext, interpolation="nearest", zorder=2, aspect="auto")
            if view == "top":
                a2.plot([M[0, 0], M[-1, 0]], [M[0, 1], M[-1, 1]], color="#4d4d4d", lw=1.1, ls=(0, (5, 4)), zorder=3)
                a2.plot(M[:, 0], M[:, 1], color="#9a9a9a", lw=1.0, zorder=3)
                if sp["st"] == 1:
                    Dp = D["Dpel"]
                    a2.plot(Dp[:, 0], Dp[:, 1], color=REG_COL["D"], lw=1.0, ls=(0, (2, 2)), zorder=3)
                    a2.plot(M[:sp["t"] + 1, 0], M[:sp["t"] + 1, 1], color="#191919", lw=2.0, zorder=3)
                    a2.plot(M[sp["t"], 0], M[sp["t"], 1], "o", color="#191919", ms=7, zorder=9)
            if sp.get("_src") is not None:
                P, S, c = sp["_src"]
                a2.scatter(P[:, i], P[:, j], s=S * 0.7, c=c, edgecolors="white", linewidths=0.4, zorder=7)
            for hs, fcs, ec, lw, ls, z in self.p2[view]:
                a2.add_collection(PolyCollection(hs, facecolors=fcs, edgecolors=ec, linewidths=lw, linestyles=ls, zorder=z))
            for P, V, c in self.arrows:
                a2.quiver(P[:, i], P[:, j], V[:, i], V[:, j], angles="xy", scale_units="xy", scale=1, color=c, width=0.005,
                          headwidth=3.5, zorder=8)
            u0, u1, v0, v1 = W["lim2"][view]
            a2.set_xlim(u0, u1); a2.set_ylim(v0, v1)
            a2.set_aspect("equal", adjustable="box", anchor="W")
            a2.set_title("вид сбоку (x–z)" if view == "side" else "вид сверху (x–y)", fontsize=11, loc="left", color=TXT)
            a2.tick_params(labelsize=8, colors=TXT2)
            for s in a2.spines.values():
                s.set_color("#cccccc")
        self.timebar(fig)

    def _ppm(self, ax):
        from mpl_toolkits.mplot3d import proj3d
        x0, x1, y0, y1 = self.W["lim"]
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 1.0])
        pts = [c, c + [1, 0, 0], c + [0, 0, 1]]
        xy = [ax.transData.transform(proj3d.proj_transform(*p, ax.get_proj())[:2]) for p in pts]
        return 0.5 * (np.linalg.norm(xy[1] - xy[0]) + np.linalg.norm(xy[2] - xy[0]))

    def timebar(self, fig):
        W, sp = self.W, self.sp
        T = W["T"]
        ax = fig.add_axes([0.14, 0.035, 0.835, 0.083])
        ax.set_xlim(0, T * 0.02)
        rows = W["rows"] if sp["st"] >= 2 else []
        n = max(1, len(rows))
        if rows:
            for k, r in enumerate(rows):
                y = n - 1 - k
                col = REG_COL[r["reg"]] if r["sig"] else "#d5d5d5"
                hl = sp.get("ghost") and W["qs"][sp["ghost"]]["region"] == r["reg"]
                ax.broken_barh([(a * 0.02, (b - a) * 0.02) for a, b in r["iv"]], (y - 0.36, 0.72), facecolors=col,
                               edgecolors=TXT if hl else "none", linewidth=1.2)
                ax.text(-0.006, (y + 0.5) / n, r["lab"] + ("  ✓ значимо" if r["sig"] else ""), transform=ax.transAxes,
                        ha="right", va="center", fontsize=8, color=TXT if r["sig"] else TXT2,
                        weight="bold" if r["sig"] else "normal")
            ax.set_ylim(-0.5, n - 0.5)
        else:
            ax.broken_barh([(0, T * 0.02)], (-0.2, 0.4), facecolors="#e6e6e6")
            ax.text(-0.006, 0.5, "время", transform=ax.transAxes, ha="right", va="center", fontsize=9, color=TXT2)
            ax.set_ylim(-1, 1)
        if sp.get("t") is not None:
            ax.axvline(sp["t"] * 0.02, color=TXT, lw=1.6)
        ax.set_yticks([])
        ax.tick_params(labelsize=8, colors=TXT2, pad=1)
        ax.set_xlabel("с", fontsize=8, color=TXT2, labelpad=0)
        ax.xaxis.set_label_coords(1.012, -0.08)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        if sp.get("speed"):
            fig.text(0.012, 0.128, f"скорость {sp['speed']}" if sp["speed"] != "пауза" else "стоп-кадр", fontsize=10,
                     color=TXT2)


def _rgb(c):
    from matplotlib.colors import to_rgb
    return tuple(to_rgb(c))


def header(fig, W, wi, st, sub):
    D = W["D"]; spec = D["spec"]
    fig.text(0.012, 0.975, f"{st} · {STAGES[st]}" if isinstance(st, int) and st in STAGES else st, fontsize=24,
             weight="bold", color=TXT, va="top")
    fig.text(0.012, 0.925, wrap(sub, 100 if spec.get("note") else 140), fontsize=12.5, color=TXT2, va="top",
             linespacing=1.3)
    fig.text(0.99, 0.982, f"окно {wi + 1}/6 · {D['family']} · {D['wid']}", fontsize=9, color=TXT2, ha="right", va="top")
    if spec.get("note"):
        c = "#a50f15" if "ложное" in spec["note"] else ("#8c510a" if "post-hoc" in spec["note"] else TXT)
        fig.text(0.99, 0.955, wrap(spec["note"], 64), fontsize=10.5, color=c, ha="right", va="top", weight="bold",
                 bbox=dict(fc="white", ec=c, boxstyle="round,pad=0.35"))


def cm(x):
    return f"{100 * x:+.1f} см"


def render_spec(gi, sp):
    import matplotlib.pyplot as plt
    fig = _FIG
    fig.clf()
    fig.patch.set_facecolor("white")
    sp = dict(sp, gi=gi)
    if sp["st"] == "intro":
        intro(fig); return fig
    wi = sp["w"]; W = _W[wi]; D = W["D"]; spec = D["spec"]
    if sp["st"] == 0:
        sub = [(spec["note"], "#a50f15" if "ложное" in spec["note"] else ("#8c510a" if "post-hoc" in spec["note"] else TXT))] \
            if spec.get("note") else []
        card(fig, [spec["title"], spec["does"], f"окно движения: {D['wid']}",
                   f"семейство: {D['family']}   ·   группа: {D['group']}   ·   длина {D['T'] * 0.02:.1f} с"],
             [(wrap(s, 120), c) for s, c in sub])
        return fig
    G = Draw(fig, W, sp)
    t = sp.get("t", W["tpk"])
    S = len(D["kind"])
    allS = np.arange(S)
    grey = np.tile(np.array(BODY_RGB), (S, 1))
    st = sp["st"]
    F = D["field"]
    q_of = W["qs"]
    if st == 1:
        G.body(D["wM"], t, allS, grey, 0.95)
        qD = q_of[D["Dname"]]
        G.body(qD["world"], t, allS, np.array(_rgb(REG_COL["D"])) * 0.6 + 0.4, 0.28, z2=4)
        sub = ("Серое тело — человек (M), как он прошёл окно. Пунктир на полу — прямая старт → цель; светлый призрак — "
               "ленивая ходьба D(M): как шёл бы человек по прямой обычной походкой, если бы ничего не мешало.")
        legend(fig, [("#7f7f7f", "человек M"), (REG_COL["D"], "ленивая ходьба D(M)"), ("#4d4d4d", "прямая старт → цель")])
    elif st in (2, 8):
        hv = W["heat"][t]
        rgb = grey.copy()
        on = hv >= HEAT_LO
        rgb[on] = heat_rgb(hv[on])
        G.body(D["wM"], t, allS, rgb, 0.97)
        # black arrows: lazy part -> actual part (largest deviations at this frame)
        P, V = [], []
        for q in D["qs"]:
            if not (q["kind"] == "regional" or (q["name"] == D["Dname"] and q["sig"])):
                continue
            for s in np.where(q["dev_mask"][t])[0]:
                P.append(q["world"]["centers"][t, s]); V.append(D["wM"]["centers"][t, s] - q["world"]["centers"][t, s])
        if P:
            P = np.array(P); V = np.array(V)
            o = np.argsort(-np.linalg.norm(V, axis=1))[:6]
            G.arrows.append((P[o], V[o], "#191919"))
        if st == 2:
            sub = ("Цвет части тела — насколько она ушла от своей ленивой версии (жёлтый 10 см → красный 45+ см); "
                   "чёрная стрелка — само отклонение (откуда → куда). Внизу: когда и какой частью; цветом — значимые.")
        else:
            sub = ("Отклонения есть, но маленькие: ни одна ленивая версия не выходит за тело человека дальше порога. "
                   "Итог: EMPTY — генератор ничего не ставит (и не должен).")
            G.labels.append((np.r_[D["M"][t, :2], 2.0], "EMPTY: коробок нет", OK_COL))
        legend(fig, [(heat_rgb(np.array([0.12]))[0], "отклонение ~10 см"), (heat_rgb(np.array([0.27]))[0], "~25 см"),
                     (heat_rgb(np.array([0.45]))[0], "45+ см"), ("#191919", "стрелка: ленивая → настоящая")])
    elif st == 3:
        G.body(D["wM"], t, allS, grey, 0.55)
        for name in sp["done"]:
            q = q_of[name]
            G.vox.append((q["B"], REG_COL[q["region"]], 0.28))
        if sp.get("allvox"):
            C = F["C"] if F else np.zeros(0, int)
            G.vox.append((C, "#41ab5d", 0.45))
            extra = W["extra"]
            sub = ("V_Δ — все такие клетки вместе: места, где препятствие объяснило бы манёвр."
                   + (f" Сюда же добавлены ещё {len(extra)} похожие ленивые версии ("
                      + ", ".join(q["name"] for q in extra) + ")." if extra else ""))
        else:
            q = q_of[sp["ghost"]]
            col = REG_COL[q["region"]]
            G.body(q["world"], t, np.where(q["part"])[0], np.array(_rgb(col)), 0.55, z2=6)
            lit = q["B"][q["first"] <= t]
            G.vox.append((lit, col, 0.55))
            sub = (f"«{IF_TXT[q['region']]}». Светятся клетки 5 см, которые эта ленивая версия заняла бы, а человек — нет "
                   f"(с запасом 5 см): {len(lit)} из {len(q['B'])}.")
        legend(fig, [("#7f7f7f", "человек M")] + [(REG_COL[q_of[n]["region"]], REG_RU[q_of[n]["region"]])
                                                 for n in sp["done"] + ([sp["ghost"]] if sp.get("ghost") else [])][:4])
    elif st == 4:
        G.body(D["wM"], t, allS, grey, 0.75)
        A = F["arrows"]
        qa = q_of[A["q"]]
        G.body(qa["world"], t, np.where(qa["part"])[0], np.array(_rgb(REG_COL[qa["region"]])), 0.30, z2=4)
        G.vox.append((F["C"], "#41ab5d", 0.07 if len(F["C"]) > 800 else 0.14))
        o = np.argsort(-F["wt"])
        k = int(round(sp["src"] * len(o)))
        P = F["src"][o[:k]]; Wt = F["wt"][o[:k]]
        sp["_src"] = (P, 25 + 260 * Wt / F["wt"].max(), PUSH_COL)
        if sp["phi"] > 0:
            sp["_phi2"] = {"side": (*F["side"], sp["phi"]), "top": (*F["top"], sp["phi"])}
            X, U, Fv = F["p3"]
            m = Fv > Fv.max() * 0.04
            if m.any():
                hx = 0.025
                xs, us, fv = X[m], U[m], Fv[m] / Fv.max()
                if F["plane"] == "xz":
                    quad = np.stack([np.stack([xs - hx, np.full_like(xs, F["yc"]), us - hx], -1),
                                     np.stack([xs + hx, np.full_like(xs, F["yc"]), us - hx], -1),
                                     np.stack([xs + hx, np.full_like(xs, F["yc"]), us + hx], -1),
                                     np.stack([xs - hx, np.full_like(xs, F["yc"]), us + hx], -1)], 1)
                else:
                    quad = np.stack([np.stack([xs - hx, us - hx, np.full_like(xs, F["zc"])], -1),
                                     np.stack([xs + hx, us - hx, np.full_like(xs, F["zc"])], -1),
                                     np.stack([xs + hx, us + hx, np.full_like(xs, F["zc"])], -1),
                                     np.stack([xs - hx, us + hx, np.full_like(xs, F["zc"])], -1)], 1)
                import matplotlib
                fc = np.asarray(matplotlib.colormaps["Greens"](0.25 + 0.75 * fv))
                fc[:, 3] = sp["phi"] * (0.10 + 0.40 * fv)
                G.polys.append((quad, fc, fc.copy(), 0.0, "solid"))
        if sp["arr"] > 0:
            n = max(1, int(round(sp["arr"] * len(A["P"]))))
            dv = A["DV"][:n]; pu = A["PU"][:n]
            G.arrows.append((A["P"][:n], _unit(dv) * 0.35, "#191919"))
            G.arrows.append((A["P"][:n], _unit(pu) * 0.35, PUSH_COL))
        sub = ("Из клеток V_Δ решается задача: найти немного источников (зелёные точки, размер = вес), которые "
               "перекрывают каждую значимую ленивую версию. Их сумма — поле Φ (зелёная заливка).")
        if sp["arr"] > 0:
            sub = (f"Поле толкает туда же, куда человек и отклонился: зелёная стрелка −∇Φ (толчок поля) рядом с чёрной "
                   f"(настоящее отклонение); средний косинус {A['cos']:.2f}." if A["cos"] >= 0.5 else
                   f"Здесь поле толкает лишь отчасти туда же, куда человек отклонился (средний косинус {A['cos']:.2f}): "
                   "зелёная стрелка −∇Φ — толчок поля, чёрная — настоящее отклонение.")
        legend(fig, [("#41ab5d", "клетки V_Δ"), (PUSH_COL, "источники поля / толчок −∇Φ"), ("#191919", "отклонение человека")])
    elif st == 5:
        fit = D["fits"][sp["fit"]]
        ph = sp["phase"]
        G.vox.append((fit["blob"], "#41ab5d", 0.08 if len(fit["blob"]) > 800 else 0.2))
        if F:
            sp["_src"] = (F["src"], 25 + 200 * F["wt"] / F["wt"].max(), PUSH_COL)
        rgb = grey.copy()
        if ph == "blob":
            G.body(D["wM"], t, allS, grey, 0.6)
            sub = "Скопление клеток с источниками поля (зелёное) — заготовка коробки."
        elif ph == "shrink":
            stp = fit["shrink"][sp["i"]]
            c = stp["clear"]
            ok = c >= CLEAR
            rgb[stp["shape"]] = _rgb(OK_COL if ok else BAD_COL)
            G.body(D["wM"], stp["t"], allS, rgb, 0.85)
            G.obst([stp["box"]], OK_COL if ok else BAD_COL, 0.20, lw=2.0, ls=(0, (4, 3)))
            sp["_read"] = (f"зазор до человека: {cm(c)}   (нужно ≥ +5 см)", OK_COL if ok else BAD_COL)
            sub = (f"Коробка отступает от человека шаг за шагом (шаг {sp['i'] + 1}/{len(fit['shrink'])}), пока человек не "
                   "проходит в 5 см от неё в самый близкий момент (показан этот кадр; ближайшая часть тела подсвечена).")
        elif ph == "grow":
            b = fit["grow"][sp["i"]]
            G.body(D["wM"], t, allS, grey, 0.7)
            G.obst([b], NEW_COL, 0.16, lw=2.0)
            sp["_read"] = ("растёт наружу, пока зазор ≥ 5 см", OK_COL)
            sub = ("Потом каждая грань растёт наружу (до 60 см), пока человек остаётся в 5 см от коробки: стены и барьеры "
                   "вытягиваются поперёк пути.")
        else:
            G.body(D["wM"], t, allS, grey, 0.7)
            sups = fit["sup"]
            kinds = {s.get("kind") for s in sups}
            p = min(1., (sp["k"] + 1) / 12) if ph == "sup" else 1.
            G.obst([fit["main"]], NEW_COL, 0.16, lw=2.0)
            if sups:
                G.obst(sups, NEW_COL, 0.16 * p, lw=1.6)
            if "wall_support" in kinds:
                sub = ("Навесной плите нужна опора: стойки не помещаются, поэтому плита держится на стенке-панели с одного "
                       "края (post-hoc вариант edge_support).")
            elif "post" in kinds:
                sub = "Навесной плите нужны опоры: плита удлиняется, пока по краям не встанут две стойки, не задевая человека."
            else:
                sub = "Коробка стоит на полу — опоры не нужны."
            if ph == "done":
                expl = ", ".join(dict.fromkeys(REG_RU[q_of[n]["region"]] for n in fit["explains"]))
                sub = f"Коробка готова. Она объясняет: {expl}."
                sp["_read"] = (f"итог: {fit['main'].get('kind')}, {200 * fit['main']['half'][0]:.0f}×"
                               f"{200 * fit['main']['half'][1]:.0f}×{200 * fit['main']['half'][2]:.0f} см", NEW_COL)
        legend(fig, [("#41ab5d", "заготовка (клетки поля)"), (BAD_COL, "задевает человека"), (OK_COL, "зазор ≥ 5 см"),
                     (NEW_COL, "новая коробка")])
    elif st == 6:
        G.obst(D["boxes_new"], NEW_COL, 0.16, lw=2.0)
        if sp["phase"] == "M":
            c = W["clearM"][t]
            rgb = grey.copy()
            rgb[W["clearS"][t]] = _rgb(OK_COL if c >= CLEAR else BAD_COL)
            G.body(D["wM"], t, allS, rgb, 0.95)
            sp["_read"] = (f"зазор сейчас {cm(c)}   ·   минимум за окно {cm(W['clearM'].min())}",
                           OK_COL if W["clearM"].min() >= CLEAR - 1e-4 else BAD_COL)
            sub = "Человек с готовыми коробками: в каждый момент он проходит не ближе 5 см (зелёный — ближайшая часть тела)."
        elif sp["phase"] == "ghost":
            q = q_of[sp["ghost"]]
            sep = q["sep_new"][t]
            pen = -q["sep_new"].min()
            blocked = pen > MIN_PEN
            G.body(D["wM"], t, allS, grey, 0.35)
            col = np.tile(np.array(_rgb(REG_COL[q["region"]])), (S, 1))
            hit = sep < -MIN_PEN
            fl = sp.get("flash")
            if fl is not None and (fl // 3) % 2 == 0:
                col[hit] = _rgb(BAD_COL if blocked else GREY_FLASH)
            G.body(q["world"], t, np.where(q["part"])[0], col, 0.7, z2=6)
            if fl is not None:
                s0 = int(np.argmin(q["sep_new"][t]))
                txt = f"BLOCKED +{100 * pen:.0f} см" if blocked else "не объяснено"
                G.labels.append((q["world"]["centers"][t, s0] + [0, 0, 0.25], txt,
                                 BAD_COL if blocked else GREY_FLASH))
            sub = (f"Ленивая версия «{IF_TXT[q['region']]}» упирается в коробку (красным — где): коробка объясняет манёвр."
                   if blocked else f"Ленивая версия «{IF_TXT[q['region']]}» проходит — эта часть манёвра не объяснена.")
        else:
            G.body(D["wM"], t, allS, grey, 0.8)
            ex = W["extra"]
            nb = sum(-q["sep_new"].min() > MIN_PEN for q in ex)
            sub = f"Ещё {len(ex)} похожие ленивые версии ({', '.join(q['name'] for q in ex)}): заблокированы {nb} из {len(ex)}."
        legend(fig, [(NEW_COL, "новые коробки"), (OK_COL, "зазор ≥ 5 см"), (BAD_COL, "ленивая версия упирается"),
                     (GREY_FLASH, "не объяснено")])
    elif st == 7:
        G.obst(D["boxes_new"], NEW_COL, 0.05, lw=0.8)
        if sp["phase"] == "none":
            G.body(D["wM"], t, allS, grey, 0.9)
            sub = ("Старый COS здесь ничего не поставил (окно без события по его правилам). Новый генератор поставил "
                   "коробку, потому что ленивые версии выходят за тело человека.")
            G.labels.append((np.r_[D["M"][t, :2], 2.05], "старый COS: пусто", OLD_COL))
        else:
            al = min(1., (sp["k"] + 1) / 15) if sp["phase"] == "fade" else 1.
            G.obst(D["boxes_old"], OLD_COL, 0.10 * al, lw=2.0, ls=(0, (5, 3)))
            if sp["phase"] == "fade":
                G.body(D["wM"], t, allS, grey, 0.9)
                sub = (f"Красный пунктир — сцена старого генератора COS для этого же окна ({', '.join(D['old_kinds'] or [])}). "
                       "Чёрный контур — новые коробки.")
            else:
                q = q_of[sp["ghost"]]
                sep = q["sep_old"][t]
                pen = -q["sep_old"].min()
                blocked = pen > MIN_PEN
                G.body(D["wM"], t, allS, grey, 0.35)
                col = np.tile(np.array(_rgb(REG_COL[q["region"]])), (S, 1))
                if blocked and (sp["k"] // 4) % 2 == 0:
                    col[sep < -MIN_PEN] = _rgb(BAD_COL)
                G.body(q["world"], t, np.where(q["part"])[0], col, 0.7, z2=6)
                s0 = int(np.argmin(sep))
                txt = f"старый: BLOCKED +{100 * pen:.0f} см" if blocked else \
                    ("старый: задевает на " + f"{100 * max(pen, 0):.0f} см — мало" if pen > 0 else "старый: мимо")
                G.labels.append((q["world"]["centers"][t, s0] + [0, 0, 0.25], txt, OLD_COL if blocked else TXT2))
                nb = -q["sep_new"].min()
                sub = (f"«{IF_TXT[q['region']]}»: старая сцена {'тоже блокирует' if blocked else 'не блокирует'} эту ленивую "
                       f"версию (новая: {'BLOCKED' if nb > MIN_PEN else 'нет'} +{100 * max(nb, 0):.0f} см).")
        legend(fig, [(OLD_COL, "старый COS (пунктир)"), (NEW_COL, "новые коробки (контур)")])
    G.render()
    header(fig, W, wi, st if st != 8 else "Итог", sub)
    if sp.get("_read"):
        txt, c = sp["_read"]
        fig.text(0.015, 0.86, txt, fontsize=16, weight="bold", color=c, va="top")
    return fig


def _work(job):
    lo, hi, specs, tmp = job
    for gi in range(lo, hi):
        fig = render_spec(gi, specs[gi - lo])
        fig.savefig(Path(tmp) / f"f{gi:05d}.png", dpi=100, facecolor="white")
    return hi - lo


def cmd_render(a):
    import multiprocessing as mp
    Ws = [derive(pickle.load(open(Path(a.work) / f"{s['wid']}.pkl", "rb"))) for s in WINDOWS]
    specs, marks = plan(Ws)
    print("frames", len(specs), "duration", len(specs) / FPS, "s", flush=True)
    tl = []
    for k, m in enumerate(marks):
        end = marks[k + 1]["frame"] if k + 1 < len(marks) else len(specs)
        tl.append(dict(window=WINDOWS[m["w"]]["wid"] if m["w"] >= 0 else "intro", stage=m["stage"],
                       start_s=round(m["frame"] / FPS, 2), end_s=round(end / FPS, 2), first_frame=m["frame"]))
    json.dump(tl, open(Path(a.work) / "timeline.json", "w"), indent=1)
    only = [int(x) for x in a.only.split(",")] if a.only else None
    tmp = Path(a.frames or tempfile.mkdtemp(prefix="pfgen_", dir=a.work)); tmp.mkdir(parents=True, exist_ok=True)
    idx = only if only is not None else list(range(len(specs)))
    if only is not None:
        _init(a.work)
        for gi in idx:
            render_spec(gi, specs[gi]).savefig(tmp / f"f{gi:05d}.png", dpi=100, facecolor="white")
        print("rendered", idx, "->", tmp, flush=True)
        return
    chunk = 40
    jobs = [(lo, min(lo + chunk, len(specs)), specs[lo:min(lo + chunk, len(specs))], str(tmp))
            for lo in range(0, len(specs), chunk)]
    t0 = time.time(); done = 0
    with mp.get_context("fork").Pool(a.jobs, initializer=_init, initargs=(a.work,)) as pool:
        for n in pool.imap_unordered(_work, jobs):
            done += n
            if done % 400 < chunk:
                print(f"  {done}/{len(specs)} frames, {time.time() - t0:.0f} s", flush=True)
    if a.stills:
        st = Path(a.stills); st.mkdir(parents=True, exist_ok=True)
        import shutil
        frac = {0: 0.5, 1: 0.6, 2: 0.6, 3: 0.75, 4: 0.97, 5: 0.93, 6: 0.97, 7: 0.9, 8: 0.6}
        names = {0: "title", 1: "trajectory", 2: "deviation", 3: "lazy_versions", 4: "field", 5: "boxes", 6: "check",
                 7: "old_cos", 8: "verdict"}
        for r in tl:
            if r["window"] == "intro":
                continue
            wi = [w["wid"] for w in WINDOWS].index(r["window"])
            f0, f1 = round(r["start_s"] * FPS), round(r["end_s"] * FPS)
            pick = f0 + int(frac[r["stage"]] * (f1 - f0 - 1))
            if wi == 0 or (wi == 4 and r["stage"] in (6,)) or (wi == 1 and r["stage"] == 5):
                tag = {0: "arms_raised", 1: "duck_posthoc", 4: "false_positive_turn"}[wi]
                shutil.copy(tmp / f"f{pick:05d}.png", st / f"{tag}_s{r['stage']}_{names[r['stage']]}.png")
        print("stills ->", st, flush=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(tmp / "f%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(a.crf), "-preset", "slow", a.mp4], check=True)
    if not a.keep:
        for f in tmp.glob("*.png"):
            f.unlink()
        tmp.rmdir()
    print("video", a.mp4, len(specs) / FPS, "s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "render"))
    ap.add_argument("--out"); ap.add_argument("--work"); ap.add_argument("--mp4"); ap.add_argument("--stills")
    ap.add_argument("--jobs", type=int, default=10); ap.add_argument("--only", default="")
    ap.add_argument("--frames", default=""); ap.add_argument("--crf", type=int, default=24)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    if a.cmd == "prep":
        cmd_prep(a)
    else:
        cmd_render(a)


if __name__ == "__main__":
    main()
