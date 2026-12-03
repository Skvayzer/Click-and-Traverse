#!/usr/bin/env python3
"""Component checks of PF v2 referenced by the conformance table (docs/cos_pf_v2.md). Each check prints PASS/FAIL and
the measured numbers; all are written to ~/nat_data/pfgen/v2/selfcheck.json.

  python scripts/pfv2_selfcheck.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
V2 = Path.home() / "nat_data/pfgen/v2"

from cat_mjlab.collision import box_box_separation  # noqa: E402
from cat_mjlab.pfv2 import explain, geom as G, motion, sig, stage2  # noqa: E402
from cat_mjlab.pfv2.kkt import Features, qpos_of  # noqa: E402

R = {}


def rep(name, ok, **kw):
    R[name] = dict(ok=bool(ok), **{k: (float(v) if isinstance(v, (np.floating, float, int)) else v) for k, v in kw.items()})
    print(("PASS " if ok else "FAIL ") + name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in R[name].items() if k != "ok"},
          flush=True)


def rand_boxes(n, g):
    c = torch.tensor(g.uniform(-0.5, 0.5, (n, 3)), dtype=torch.float32)
    h = torch.tensor(g.uniform(0.05, 0.4, (n, 3)), dtype=torch.float32)
    psi = torch.tensor(g.uniform(-np.pi, np.pi, n), dtype=torch.float32)
    return c, G.rotz_t(psi), h


def review_invariants(geom, kin, cyc, W, body):
    """Neon code review §5(f) invariants (bug fixes after the review, 2026-12-03). W: straight walk (T = 150, along +x),
    used as both M and D; body: its 100 Hz Body."""
    from cat_mjlab.cos.synth import MARGIN, Body
    from cat_mjlab.pfv2.grid import Grid, Sweeper, ZMAX
    sw = Sweeper(geom)
    hp = dict(stage2.HP2, kkt=False)
    # (i) the D margin is > 0 when nothing blocks D: every structure off, or on but clear of D, or only supports in D;
    #     positive control: a box on the path that D walks through gives 0. Unused slots sit at x0 = y0 = 0 (D's start).
    T_ = stage2.Terms(geom, sw, W, [W], [], {"M": 0.}, np.arange(0, len(W), 2), 0.04)
    gb = lambda x, y: dict(topo="grounded", x=x, y=y, psi=0., hu=0.2, hv=0.3, z0=0., z1=1.5)
    sc = stage2.Scenes([[gb(1.5, 0.)], [gb(1.5, 3.0)], [gb(1.5, 0.)],
                        [dict(topo="bridge", x=1.5, y=0., psi=0., hu=0.15, hv=0.12, z0=1.95, z1=2.05)]])
    with torch.no_grad():
        sc.p[0, 0, 9] = -20.                                         # scene 0: the on-path box is switched off
        L, parts = stage2.objective(sc, T_, hp, hp["rho1"], 1e-3, torch.full((4,), 0.08),
                                    {"_cut": hp["rho1"] + hp["cull"]})
        bx = sc.boxes(1e-3)
    dm = parts["dmargin"].tolist()
    posts = [dict(center=bx["c"][3, 0, j].tolist(), half=bx["h"][3, 0, j].tolist(), yaw=0.) for j in (1, 2)]
    post_pen = float(Body(geom, W).sep(posts)[0].min())
    d_origin = float(np.linalg.norm(W[:, :2], axis=1).min())
    rep("REV.dmargin_positive_when_D_unblocked", dm[0] > 0 and dm[1] > 0 and dm[3] > 0 and dm[2] == 0 and post_pen < 0,
        off_on_path=dm[0], on_clear_of_D=dm[1], blocking_control=dm[2], supports_only_in_D=dm[3],
        support_sep_to_D=post_pen, D_min_dist_to_unused_slot_origin=d_origin, delta=hp["delta"])
    # (ii) the masked check (and the alignment) ignore supports; control: the same box as role "main" is counted
    q = dict(q=W, mask=np.ones((len(W), geom.n_shapes), bool))
    box = dict(center=[1.5, 0., 0.75], half=[0.1, 0.1, 0.75], yaw=0., kind="post", structure=0, support=True)
    far = dict(center=[1.5, 5., 1.0], half=[0.2, 0.2, 0.1], yaw=0., role="main", kind="bridge", structure=0,
               support=False)
    pen_sup, _ = explain.masked_pen(geom, sw, q, [dict(box, role="support"), far])
    pen_main, _ = explain.masked_pen(geom, sw, q, [dict(box, role="main", support=False), far])
    Wq = W.copy(); Wq[:, 1] += 0.3                                   # a counterfactual displaced sideways
    qa = dict(q=Wq, mask=q["mask"])
    al_sup = explain.alignment(geom, sw, W, [qa], [dict(box, role="support")], hp["rho1"])
    al_main = explain.alignment(geom, sw, W, [qa], [dict(box, role="main", support=False)], hp["rho1"])
    rep("REV.masked_check_ignores_supports", pen_sup == 0. and pen_main > 0.01 and al_sup != al_sup and al_main == al_main,
        pen_support=pen_sup, pen_same_box_as_main=pen_main, alignment_supports_only=al_sup,
        alignment_same_box_as_main=al_main)
    # (iii) seal keeps the cantilever aspect <= 0.8 and never overlaps a room wall. Cantilever slab above the head on the
    #       +y side, wall outside it; room walls at |y| = 1.6 (inner faces). From the main element alone the old limit
    #       was 0.1 m too far (the wall is outside the slab) and the reach grew without the wall length.
    cs = stage2.Scenes([[dict(topo="cantilever", x=2.0, y=0.6, psi=0., hu=0.3, hv=0.4, z0=1.7, z1=1.8, side=1.,
                              Lw=0.6, tw=0.05)]])
    cb = stage2.to_boxes(cs, 0)
    L_ = float(W[:, 0].max() + 2.)
    walls = [dict(center=[L_ / 2 - 1, s * 1.7, 1.1], half=[L_ / 2 + 1, 0.1, 1.1], yaw=0., role="wall", kind="room_wall")
             for s in (1., -1.)]
    sealed, slog = stage2.seal(geom, W, cb, walls, 0.08)
    mn = next(b for b in sealed if b["role"] == "main"); wl = next(b for b in sealed if b["kind"] == "cant_wall")
    aspect = mn["half"][1] / wl["half"][0]
    wsep = float(stage2._box_sep(sealed, walls).min())
    rep("REV.seal_aspect_and_walls", bool(slog) and aspect <= 0.8 + 1e-6 and wsep >= -1e-6
        and stage2.overlaps(sealed + walls)[0],
        ext=slog[0]["ext"] if slog else 0., aspect_after=aspect, aspect_before=cb[0]["half"][1] / cb[1]["half"][0],
        wall_len_after=2 * wl["half"][0], min_sep_to_room_walls=wsep, role_kinds=[(b["role"], b["kind"]) for b in cb])
    # (iv) shrink_verify fixes a 5 mm bottom-face violation in ONE step: bottom face (axis 2, side -1) moves up, the top
    #      stays, and the posts grow up to the raised bottom. The slab is long along the walk (x 0.8-2.8 m) so the
    #      closest point lies inside its bottom face (the short slab of H.shrink_verify above is violated at two
    #      different contacts - its bottom face, then its +x side face at another frame - so it takes two steps;
    #      reported below as edge_case_*)
    def bridge(zb, xc=1.8, hx=1.0):
        slab = dict(center=[xc, 0., zb + 0.05], half=[hx, 1.0, 0.05], yaw=0., role="main", kind="bridge", structure=0,
                    support=False)
        return [slab] + [dict(center=[xc, sg * 0.95, zb / 2], half=[0.05, 0.05, zb / 2], yaw=0., role="support",
                              kind="post", structure=0, support=True) for sg in (1., -1.)]
    z = 1.6
    for _ in range(3):
        z -= float(body.sep(bridge(z))[0].min()) - MARGIN
    b0 = bridge(z - 0.005)
    b1, v1, s1 = stage2.shrink_verify(geom, W, W, b0)
    top0, top1 = b0[0]["center"][2] + b0[0]["half"][2], b1[0]["center"][2] + b1[0]["half"][2]
    bot1 = b1[0]["center"][2] - b1[0]["half"][2]
    post_gap = max(abs(p["center"][2] + p["half"][2] - bot1) for p in b1[1:])
    sh = s1["shrinks"]
    ze = 1.6                                                          # edge case: the short slab of H.shrink_verify
    for _ in range(3):
        ze -= float(body.sep(bridge(ze, 1.0, 0.2))[0].min()) - MARGIN
    _, _, se = stage2.shrink_verify(geom, W, W, bridge(ze - 0.005, 1.0, 0.2))
    rep("REV.shrink_one_step_bottom_face", s1["ok"] and len(sh) == 1 and sh[0]["axis"] == 2 and sh[0]["side"] < 0
        and abs(sh[0]["normal"][2]) > 0.99 and abs(top1 - top0) < 1e-6 and post_gap < 1e-6 and stage2.overlaps(b1)[0],
        shrinks=len(sh), axis=sh[0]["axis"] if sh else None, side=sh[0]["side"] if sh else None,
        normal=sh[0]["normal"] if sh else None, pre_violation=s1["pre_violation"], by=sh[0]["by"] if sh else None,
        top_change=top1 - top0, post_top_gap=post_gap, m_clear_after=v1["m_clear"],
        edge_case_shrinks=[(x["axis"], x["side"], round(x["by"], 5), [round(v, 3) for v in x["normal"]])
                           for x in se["shrinks"]], edge_case_ok=se["ok"])
    # (v) Sweeper.frame_max at z = ZMAX: a walk lifted so its body pokes above the grid top, with the grid's last x row
    #     under the body (the out-of-range stencil entries used to index past the field). Reference: the same field on
    #     a grid enlarged in x and z (zero outside the small grid) must give the same per-frame maxima.
    Wl = W[:40].copy()
    wld = sw.world(Wl)
    Wl[:, 2] += ZMAX + 0.05 - float(wld["centers"][..., 2].max())
    wld = sw.world(Wl)
    h = 0.05; nz = int(round(ZMAX / h))
    org = np.array([float(Wl[:, 0].mean()) - 1.0, -1.0, 0.])
    small = Grid(org, (20, 40, nz), h)
    big = Grid(org, (60, 40, nz + 20), h)
    fs = small.centers()[:, 2].copy()
    cb_ = big.centers(); ib = np.stack(np.unravel_index(np.arange(big.n), big.shape), -1)
    fb = np.where((ib[:, 0] < 20) & (ib[:, 2] < nz), cb_[:, 2], 0.)
    mask = np.ones((len(Wl), geom.n_shapes), bool)
    try:
        a1 = sw.frame_max(small, wld, mask, fs); err = None
    except Exception as e:                                        # noqa: BLE001
        a1, err = None, repr(e)
    a2 = sw.frame_max(big, wld, mask, fb)
    top_body = float(wld["centers"][..., 2].max())
    rep("REV.frame_max_at_zmax", err is None and np.allclose(a1, a2) and top_body > ZMAX and float(np.max(a2)) > 0,
        error=err, max_abs_diff=float(np.abs(a1 - a2).max()) if a1 is not None else None, body_top_centre=top_body,
        zmax=ZMAX, frames=len(Wl))
    # (vi) overlap barrier (parent decisions after the fixes): max(0, eps_o - sep)^2 over boxes of distinct structures,
    #      support-support pairs of one structure (legs, posts) and structure / room-wall pairs; 0 between a slab and its
    #      own supports; its gradient separates the boxes and widens a table whose legs overlap
    sc2 = stage2.Scenes([[gb(1.0, 0.), gb(1.0 + 0.402 + 0.003, 0.)],                    # 3 mm gap (half x 0.201)
                         [gb(1.0, 0.), gb(1.0 + 0.402 + 0.010, 0.)],                    # 10 mm gap
                         [dict(topo="bridge", x=1.5, y=0., psi=0., hu=0.15, hv=0.8, z0=1.6, z1=1.7)],   # own posts
                         [gb(1.0, 1.6 - 0.301 - 0.002)],                                # 2 mm from a room wall
                         [dict(topo="table", x=1.5, y=0., psi=0., hu=0.03, hv=0.5, z0=1.6, z1=1.7)]])   # legs overlap
    from cat_mjlab.cos.synth import boxes_arrays
    wa = boxes_arrays(walls)
    wt = tuple(torch.as_tensor(wa[k], dtype=torch.float32) for k in ("box_center", "box_rot", "box_half"))
    ob = stage2.overlap_barrier(sc2.boxes(1e-3), wt, 0.005)
    g_, = torch.autograd.grad(ob[0], sc2.p, retain_graph=True)
    gt_, = torch.autograd.grad(ob[4], sc2.p)
    ob = ob.detach().tolist()
    ref = []
    for b_ in range(5):
        bb = stage2.to_boxes(sc2, b_)
        e_ = 0.
        for i_, x in enumerate(bb):
            for y in bb[i_ + 1:]:
                if x["structure"] != y["structure"] or (x["support"] and y["support"]):
                    e_ += max(0., 0.005 - float(stage2._box_sep([x], [y])[0, 0])) ** 2
            e_ += sum(max(0., 0.005 - float(v)) ** 2 for v in stage2._box_sep([x], walls)[0])
        ref.append(e_)
    seps = [float(stage2._box_sep([stage2.to_boxes(sc2, b_)[0]], [stage2.to_boxes(sc2, b_)[1]])[0, 0]) for b_ in (0, 1)]
    seps.append(float(stage2._box_sep(stage2.to_boxes(sc2, 3), walls).min()))
    tb = stage2.to_boxes(sc2, 4)
    legs = [b for b in tb if b["support"]]; slab_t = next(b for b in tb if not b["support"])
    leg_seps = stage2._box_sep(legs, legs).numpy()[np.triu_indices(len(legs), 1)]
    slab_leg = float(stage2._box_sep([slab_t], legs).max())
    leg_ref = float(sum(max(0., 0.005 - v) ** 2 for v in leg_seps))
    rep("REV.overlap_barrier_margin", ob[0] > 0 and ob[1] == 0 and ob[2] == 0 and ob[3] > 0
        and leg_seps.min() < 0 and slab_leg <= 0.005 and abs(ob[4] - leg_ref) <= 1e-3 * leg_ref
        and np.allclose(ob, ref, rtol=1e-3, atol=1e-10) and float(g_[0, 1, 0]) < 0 < float(g_[0, 0, 0])
        and float(gt_[4, 0, 3]) < 0,
        gap_3mm=ob[0], gap_10mm=ob[1], slab_own_posts=ob[2], wall_2mm=ob[3], table_leg_overlap=ob[4],
        table_leg_seps=sorted(float(v) for v in leg_seps), table_slab_leg_max_sep=slab_leg,
        table_leg_pairs_only=leg_ref, reference=ref, seps=seps,
        grad_a_u_right_box=float(g_[0, 1, 0]), grad_a_u_left_box=float(g_[0, 0, 0]),
        grad_table_hu=float(gt_[4, 0, 3]))
    # (vii) finalize rejects an overlap only when it is deeper than OVERLAP_TOL = 1 cm (parent, revised) and logs the
    #       scene's max overlap: two grounded structures beside the walk overlapping by 5 mm pass the overlap check,
    #       by 15 mm fail it; a 5 mm leg-leg overlap inside one structure is also tolerated by overlaps(tol = 1 cm)
    def pair(depth):
        return [dict(center=[x_, 0.95, 0.75], half=[0.2, 0.2, 0.75], yaw=0., role="main", kind="grounded",
                     structure=k_, support=False) for k_, x_ in enumerate((1.0, 1.0 + 0.4 - depth))]
    fins = {}
    for dep in (0.005, 0.015):
        _, fin = stage2.finalize(geom, W, W, pair(dep), np.random.default_rng(0), 0.08, walls=walls)
        fins[dep] = fin
    legs5 = [dict(center=[2.0 + sg * 0.018, -0.95, 0.4], half=[0.0205, 0.0205, 0.4], yaw=0., role="support",
                  kind="leg", structure=0, support=True) for sg in (1., -1.)]
    ok5, smin5, _ = stage2.overlaps(legs5, tol=stage2.OVERLAP_TOL)
    rep("REV.overlap_tolerance_1cm", stage2.OVERLAP_TOL == 0.01 and fins[0.005]["overlap_ok"]
        and not fins[0.015]["overlap_ok"] and abs(fins[0.005]["overlap_max"] - 0.005) < 2e-4
        and abs(fins[0.015]["overlap_max"] - 0.015) < 2e-4 and ok5 and abs(smin5 + 0.005) < 2e-4
        and not stage2.overlaps(legs5)[0],
        overlap_max_5mm=fins[0.005]["overlap_max"], overlap_ok_5mm=fins[0.005]["overlap_ok"],
        overlap_max_15mm=fins[0.015]["overlap_max"], overlap_ok_15mm=fins[0.015]["overlap_ok"],
        bad_pairs_15mm=[(b["kinds"], round(b["sep"], 4)) for b in fins[0.015]["overlaps"]],
        leg_leg_5mm_sep=smin5, leg_leg_5mm_ok_at_1cm=ok5, verify_ok_5mm=fins[0.005]["shrink"]["ok"])


def main():
    torch.manual_seed(0); g = np.random.default_rng(0)
    # D: exact box SDF vs brute force (distance to a dense surface sample, sign from inside test)
    c, Rb, h = rand_boxes(200, g)
    x = torch.tensor(g.uniform(-1, 1, (200, 3)), dtype=torch.float32)
    d = G.box_sdf_local(G.to_local(x, c, Rb), h)
    u = G.to_local(x, c, Rb).numpy(); hh = h.numpy()
    q = np.abs(u) - hh
    ref = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    rep("D.box_sdf_formula", np.abs(d.numpy() - ref).max() < 1e-5, max_err=float(np.abs(d.numpy() - ref).max()))
    # D: capsule signed clearance vs brute-force sampling of the segment (1e4 points)
    e0 = torch.tensor(g.uniform(-1, 1, (200, 3)), dtype=torch.float32); e1 = e0 + torch.tensor(g.uniform(-.4, .4, (200, 3)), dtype=torch.float32)
    r = torch.full((200,), 0.05)
    s = G.capsule_signed(e0, e1, r, c, Rb, h)
    t = torch.linspace(0, 1, 10001)[None, :, None]
    pts = e0[:, None] + t * (e1 - e0)[:, None]
    bf = G.box_sdf_local(G.to_local(pts, c[:, None], Rb[:, None]), h[:, None]).amin(1) - r
    err = float((s - bf).abs().max())
    rep("D.capsule_vs_bruteforce", err < 5e-4, max_err=err, samples=10001)
    # D: box-box SAT equals cat_mjlab.collision.box_box_separation (the geometry synth.verify uses), finite grads
    c2, R2, h2 = rand_boxes(200, g)
    a = G.box_box_sat(c, Rb, h, c2, R2, h2); b = box_box_separation(c, Rb, h, c2, R2, h2)
    cp = c.clone().requires_grad_(True)
    G.box_box_sat(cp, Rb, h, c2, Rb, h2).sum().backward()                 # parallel axes (equal yaws)
    rep("D.box_box_sat_equals_collision", float((a - b).abs().max()) < 1e-5 and bool(torch.isfinite(cp.grad).all()),
        max_diff=float((a - b).abs().max()), grad_finite_parallel=bool(torch.isfinite(cp.grad).all()))
    # D (parent Q2a): SAT equals the exact distance for face-separated pairs - B above A's top face with its footprint
    # inside A's face (exact distance = vertical gap), and B beside A's +x face inside its y-z extent (= x gap)
    n = 300
    hA = torch.tensor(g.uniform(0.3, 0.6, (n, 3)), dtype=torch.float32)
    hB = torch.tensor(g.uniform(0.03, 0.12, (n, 3)), dtype=torch.float32)
    RA = G.rotz_t(torch.tensor(g.uniform(-np.pi, np.pi, n), dtype=torch.float32))
    RB = G.rotz_t(torch.tensor(g.uniform(-np.pi, np.pi, n), dtype=torch.float32))
    cA = torch.tensor(g.uniform(-1, 1, (n, 3)), dtype=torch.float32)
    gap = torch.tensor(g.uniform(0.01, 0.30, n), dtype=torch.float32)
    rB = hB[:, :2].norm(dim=-1)                                            # B's footprint circumradius
    loc = torch.stack([torch.tensor(g.uniform(-1, 1, n), dtype=torch.float32) * (hA[:, 0] - rB),
                       torch.tensor(g.uniform(-1, 1, n), dtype=torch.float32) * (hA[:, 1] - rB),
                       hA[:, 2] + gap + hB[:, 2]], -1)                       # top
    cB = cA + torch.einsum("pij,pj->pi", RA, loc)
    s_top = G.box_box_sat(cB, RB, hB, cA, RA, hA)
    ex_top = G.box_box_exact_sampled(cB, RB, hB, cA, RA, hA)
    rad = hB.norm(dim=-1)                                                   # B's circumradius (any yaw)
    loc2 = torch.stack([hA[:, 0] + gap + rad, torch.tensor(g.uniform(-1, 1, n), dtype=torch.float32) * (hA[:, 1] - rad),
                        torch.tensor(g.uniform(-1, 1, n), dtype=torch.float32) * (hA[:, 2] - hB[:, 2])], -1)   # side
    cB2 = cA + torch.einsum("pij,pj->pi", RA, loc2)
    s_side = G.box_box_sat(cB2, RB, hB, cA, RA, hA)
    ex_side = G.box_box_exact_sampled(cB2, RB, hB, cA, RA, hA)
    # analytic side distance: x-gap from A's face to B's nearest vertex along A's x axis
    Bv = torch.stack(torch.meshgrid(*[torch.tensor([-1., 1.])] * 3, indexing="ij"), -1).reshape(8, 3)
    vB = torch.einsum("pij,pkj->pki", RB, Bv[None] * hB[:, None]) + cB2[:, None]
    an_side = torch.einsum("pji,pkj->pki", RA, vB - cA[:, None])[..., 0].amin(-1) - hA[:, 0]
    e1 = float((s_top - gap).abs().max()); e2 = float((s_side - an_side).abs().max())
    e3 = float(torch.cat([s_top - ex_top, s_side - ex_side]).abs().max())
    rep("D.sat_exact_face_separated", e1 < 1e-5 and e2 < 1e-5 and e3 < 2e-3, top_vs_gap=e1, side_vs_analytic=e2,
        vs_sampled_exact=e3, pairs=2 * n)
    # D: phi = 1/3 max(0, rho - u)^3 and its derivative
    uu = torch.linspace(-0.2, 0.8, 101, requires_grad=True)
    ph = G.phi(uu, 0.3); gr, = torch.autograd.grad(ph.sum(), uu)
    rep("D.phi_cubic", torch.allclose(ph, (0.3 - uu).clamp_min(0) ** 3 / 3) and torch.allclose(gr, G.dphi(uu, 0.3)),
        phi_at_rho=float(G.phi(torch.tensor(0.3), 0.3)))
    # D/E: TorchFK feature Jacobian vs central finite differences
    from cat_mjlab.exact_geometry import ExactGeometry
    geom = ExactGeometry()
    feat = Features(geom)
    bank = pickle.load(open(V2 / "gait_bank_v2.pkl", "rb"))
    cyc = bank[0]
    q0 = np.zeros(36); q0[2] = cyc["z"][0] + 0.8; q0[3:7] = cyc["rot"][0]; q0[7:] = cyc["joints"][0]
    q0t = torch.tensor(q0[None], dtype=torch.float32)
    J = feat.jacobian(q0t)[0].numpy()                                    # [F, 35]
    fd = np.zeros_like(J); eps = 1e-3
    for k in range(35):
        dp = torch.zeros(1, 35); dp[0, k] = eps
        fp = feat(qpos_of(q0t, dp))[0].numpy(); fm = feat(qpos_of(q0t, -dp))[0].numpy()
        fd[:, k] = (fp - fm) / (2 * eps)
    e = float(np.abs(J - fd).max() / max(np.abs(fd).max(), 1e-9))
    rep("E.jacobian_vs_fd", e < 5e-3, rel_err=e, features=J.shape[0], coords=J.shape[1])
    # A: gait_bank_v2 QC holds for every cycle; v1 untouched
    fails = [i for i, c_ in enumerate(bank) if c_["qc"]["fail"]]
    worst = {k: max(c_["qc"][k] for c_ in bank) for k in ("closure", "ptp_z", "stance_var", "top_max")}
    worst["top_min"] = min(c_["qc"]["top_min"] for c_ in bank)
    rep("A.bank_v2_qc_all_pass", not fails and worst["closure"] <= 0.02 and worst["ptp_z"] <= 0.08
        and worst["stance_var"] <= 0.03 and 1.22 <= worst["top_min"] and worst["top_max"] <= 1.38,
        n=len(bank), takes=len({c_["take"] for c_ in bank}), **worst,
        all_train=all(motion.split_of(c_["take"]) == "train" for c_ in bank))
    # A: elastic path - endpoints and end tangents exact; a constant-curvature arc is kept, a bulge is cut across
    T = 300; tt = np.arange(T) * 0.02
    arc = np.stack([3 * np.sin(tt / 3), 3 * (1 - np.cos(tt / 3))], 1)
    xa = motion.elastic_path(arc, 0.3)
    dd, _ = motion.tangent(arc)
    t0 = (xa[1] - xa[0]) / np.linalg.norm(xa[1] - xa[0]); tT = (xa[-1] - xa[-2]) / np.linalg.norm(xa[-1] - xa[-2])
    u0 = dd[0] / np.linalg.norm(dd[0]); uT = dd[-1] / np.linalg.norm(dd[-1])
    x = 1.2 * tt; bul = np.stack([x, 0.6 * np.exp(-0.5 * ((x - 3.6) / 0.55) ** 2)], 1)
    xb = motion.elastic_path(bul, 0.3)
    rep("A.elastic_path", np.allclose(xa[0], arc[0]) and np.allclose(xa[-1], arc[-1]) and t0 @ u0 > 0.9999
        and tT @ uT > 0.9999, arc_max_dev=float(np.abs(xa - arc).max()), bulge_peak=0.6,
        bulge_peak_after=float(xb[:, 1].max()), tangent_cos=(float(t0 @ u0), float(tT @ uT)))
    # C: Holm-Bonferroni vs the textbook step-down rule; Null p-values monotone, GPD only above the 0.9 quantile
    pv = {"a": 0.001, "b": 0.012, "c": 0.02, "d": 0.04, "e": 0.3}
    rej = sig.holm(pv, 0.05)
    want = {"a": True, "b": True, "c": False, "d": False, "e": False}   # 0.001<=.01, .012<=.0125, .02>.0167 stops
    st = {"D": list(g.gamma(2, 0.05, 300))}
    nl = sig.Null(st, np.zeros((2, 2)), np.stack([np.eye(2)] * 2))
    ps = [nl.pvalue("D", s_)[0] for s_ in np.linspace(0, 0.8, 50)]
    rep("C.holm_and_null", rej == want and all(np.diff(ps) <= 1e-12), holm=rej, p_at_0=ps[0], p_at_max=ps[-1],
        gpd_tail=list(nl.tail.get("D", ())))
    # J/K: 100 Hz - explain.mask100 / synth.upsample sizes
    m = np.zeros((10, 35), bool); m[4, 3] = True
    m100 = explain.mask100(m)
    from cat_mjlab.cos.synth import upsample
    qq = np.repeat(q0[None], 10, 0); qq[:, 0] = np.arange(10) * 0.02
    rep("K.100Hz_sizes", len(m100) == 19 and m100[7:10, 3].all() and m100.sum() == 3 and len(upsample(qq)) == 19,
        n100=len(m100), masked=int(m100.sum()))
    # H: shrink_verify - a box 5 mm too close is shrunk and verified; one 3 cm inside M is rejected
    from cat_mjlab.cos.synth import Body, MARGIN
    from cat_mjlab.pfv2 import synth_cases as scm
    from cat_mjlab.pfv2.motion import Kin
    kin = Kin()
    W = scm.straight_walk(kin, cyc, T=150)
    from cat_mjlab.cos.synth import upsample
    body = Body(geom, upsample(W))
    def slab(z):
        return [dict(center=[1.0, 0., z + 0.05], half=[0.2, 1.0, 0.05], yaw=0., role="main", kind="bridge",
                     structure=0, support=False)]
    z = 1.6
    for _ in range(3):                                   # slab bottom such that the exact 100 Hz clearance = MARGIN
        z -= float(body.sep(slab(z))[0].min()) - MARGIN
    b1, v1, s1 = stage2.shrink_verify(geom, W, W, slab(z - 0.005))     # 5 mm violation -> shrink + verify
    b2, v2, s2 = stage2.shrink_verify(geom, W, W, slab(z - 0.03))      # 3 cm violation -> reject
    rep("H.shrink_verify", s1["ok"] and s1["shrunk"] and not s2["ok"], small_ok=s1["ok"], small_shrinks=len(s1["shrinks"]),
        small_pre_violation=s1["pre_violation"], small_m_clear_after=v1["m_clear"], small_thickness_after=2 * b1[0]["half"][2],
        big_ok=s2["ok"], big_pre_violation=s2["pre_violation"], big_reason=s2.get("reason"))
    review_invariants(geom, kin, cyc, W, body)
    json.dump(R, open(V2 / "selfcheck.json", "w"), indent=1, default=str)
    print(f"{sum(v['ok'] for v in R.values())}/{len(R)} pass")


if __name__ == "__main__":
    main()
