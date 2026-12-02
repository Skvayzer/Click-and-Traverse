#!/usr/bin/env python3
"""Diagnostic D-q0 (parent, 2026-12-03; not tuning, not evaluation; method code under cat_mjlab/pfv2 untouched).

Question: is R2_KKT ~ 0 on the TRUE beam of unit (a) a property of F2, or of the test construction? Unit (a)'s M is the
forward optimum around D0 = synth_cases.straight_walk(kin, cyc) (pfv2_unit.py), while check_e / the pipeline evaluate
the KKT residual around Dst = Ds[k_star], a default walk built from a cycle of another take.

  1. normalised KKT residual (alpha = 1) and R2_KKT (alpha* >= 0) for no box / the true beam / every perturb(truth, "beam")
     box set, with q0 = Dst (current) and q0 = D0 (oracle), same Q, tau_a, contact projection, 25 Hz frames as check_e;
     whole window and the beam frames (|x_M - 2.5| < 0.6 m, as in the unit sanity record).
  2. magnitudes: |r0| = |dJ0/dq (M)| with Dst and with D0, |J^T grad Phi_true| (Euclidean and A-norm).
  3. forward vs inverse functional: every term of synth_cases.forward_solve's closure (j0, pot, bar, con, jl, fl) is
     rebuilt here line by line (values checked against the cached solver log), its gradient at M is taken in the same
     left-perturbation coordinates as kkt.Features.jacobian, and the inverse residual with D0 is split into
       r_inv(D0, truth) = [r0_SG - g_j0 / dt] + g_total / dt - (g_bar + g_con + g_jl + g_fl) / dt,
     i.e. acceleration-discretisation mismatch, non-convergence, and the forces the inverse does not model.
     g_pot / dt vs KKTTerm's grad_q Phi_true checks the F2 force code itself.
  4. convergence: total gradient norm at the cold start (D0 under the final beam) and at M, and a re-solve from M
     (synth_cases.forward_solve, 360 more L-BFGS iterations): change of the objective and of M.

  python scripts/pfv2_diag_q0.py  -> ~/nat_data/pfgen/v2/diag_q0/diag_q0.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
NAT = Path.home() / "nat_data"
V2 = NAT / "pfgen/v2"
OUT = V2 / "diag_q0"

from cat_mjlab.cos.synth import Body, upsample  # noqa: E402
from cat_mjlab.pfv2 import motion, run, sig, synth_cases as sc_mod  # noqa: E402
from cat_mjlab.pfv2.geom import phi  # noqa: E402
from cat_mjlab.pfv2.kkt import KKT, qpos_of, quat_mul_t, sole_corners, stance  # noqa: E402
from cat_mjlab.pfv2.kktterm import KKTTerm  # noqa: E402
from cat_mjlab.pfv2.motion import DT, PHYS_FLOOR  # noqa: E402
from cat_mjlab.pfv2.pairs import PairSet  # noqa: E402
from pfv2_unit import perturb  # noqa: E402

GAMMA, KAPPA, ITERS = 1e4, 1e3, 120          # synth_cases.forward_solve defaults used by unit (a)


def fwd_terms(g, feat, q0np, qeval, boxes, *, Q, tau_a, rho, margin):
    """synth_cases.forward_solve's closure, term by term, at q = qpos_of(qeval, d), d = 0. Returns values, gradients
    [T, 35] per term (left perturbation at qeval, the coordinates of kkt.Features.jacobian)."""
    T = len(q0np)
    R_ = tau_a ** 2 * Q
    q0t = torch.as_tensor(q0np, dtype=torch.float32)
    with torch.no_grad():
        p0 = feat.points(feat(q0t))
        v0 = (p0[2:] - p0[:-2]) / (2 * DT)
        st = torch.as_tensor(stance(g, q0np, PHYS_FLOOR), dtype=torch.float32)
        c0 = sole_corners(g, q0t)
    c, Rb, h = sc_mod.boxes_tensors(boxes)
    floor = min(PHYS_FLOOR, float(c0[..., 2].min()) - 0.002)
    lo = torch.as_tensor(g.model.jnt_range[1:, 0], dtype=torch.float32)
    hi = torch.as_tensor(g.model.jnt_range[1:, 1], dtype=torch.float32)
    d = torch.zeros(T, 35, requires_grad=True)
    q = qpos_of(torch.as_tensor(qeval, dtype=torch.float32), d)
    p = feat.points(feat(q))
    v = (p[2:] - p[:-2]) / (2 * DT)
    terms = {}
    terms["j0"] = 0.5 * DT * (Q * ((p - p0) ** 2).sum() + R_ * ((v - v0) ** 2).sum())
    a = torch.tensor([0.25, 0.5, 0.75])[:, None, None]
    qa, qb = q[:-1][None], q[1:][None]
    quat_b = torch.where(((qa[..., 3:7] * qb[..., 3:7]).sum(-1, keepdim=True) < 0), -qb[..., 3:7], qb[..., 3:7])
    quat = (1 - a) * qa[..., 3:7] + a * quat_b
    sub = torch.cat([(1 - a) * qa[..., :3] + a * qb[..., :3], quat / quat.norm(dim=-1, keepdim=True),
                     (1 - a) * qa[..., 7:] + a * qb[..., 7:]], -1).reshape(-1, 36)
    ws = feat.world(torch.cat([q, sub], 0))
    ps = PairSet(g, ws, None)
    rows = ps.rows(c, h.norm(dim=-1), rho + 0.1)
    s, b, meta, _ = ps.clear(rows, c, Rb, h)
    fr = torch.cat([ps.k[kind]["f"][pp] for kind, pp in meta]) if len(s) else torch.zeros(0, dtype=torch.long)
    main = fr < T
    terms["pot"] = DT * phi(s[main], rho).sum()
    terms["bar"] = GAMMA * ((margin + 0.005 - s).clamp_min(0) ** 2).sum()
    cc = sole_corners(g, q)
    terms["con"] = KAPPA * ((((cc - c0) ** 2).sum(-1).sum(-1)) * st).sum()
    terms["jl"] = 1e3 * (((q[:, 7:] - hi).clamp_min(0) ** 2).sum() + ((lo - q[:, 7:]).clamp_min(0) ** 2).sum())
    terms["fl"] = KAPPA * ((floor - cc[..., 2]).clamp_min(0) ** 2).sum()
    vals = {k: float(v_) for k, v_ in terms.items()}
    grads = {}
    for k, v_ in terms.items():
        gr = torch.autograd.grad(v_, d, retain_graph=True, allow_unused=True)[0]
        grads[k] = torch.zeros(T, 35) if gr is None else gr.detach()
    grads["total"] = sum(grads[k] for k in terms)
    smin = float(s.min()) if len(s) else 9.
    n_bar_active = int(((margin + 0.005 - s) > 0).sum()) if len(s) else 0
    return vals, grads, dict(smin=smin, n_bar_active=n_bar_active, stance_fwd=st.numpy().astype(bool))


def delta_from(q0, M):
    """delta with qpos_of(q0, delta) = M (root translation, world rotation vector, hinges)."""
    q0t = torch.as_tensor(q0, dtype=torch.float64); Mt = torch.as_tensor(M, dtype=torch.float64)
    conj = q0t[:, 3:7] * torch.tensor([1., -1., -1., -1.], dtype=torch.float64)
    dq = quat_mul_t(Mt[:, 3:7], conj)
    dq = torch.where(dq[:, :1] < 0, -dq, dq)
    vn = dq[:, 1:].norm(dim=-1, keepdim=True)
    ang = 2 * torch.atan2(vn, dq[:, :1])
    rv = torch.where(vn > 1e-12, dq[:, 1:] / vn.clamp_min(1e-12) * ang, 2 * dq[:, 1:])
    return torch.cat([Mt[:, :3] - q0t[:, :3], rv, Mt[:, 7:] - q0t[:, 7:]], -1).float()


def anorm2(x, A):
    return float(torch.einsum("ti,tij,tj->", x, A, x))


def resid_r2(r0, g, A):
    """(normalised residual at alpha = 1, R2 with the optimal alpha >= 0, alpha*) - kkt.KKT.r2's formula, any r0 / A."""
    a_rr = torch.einsum("ti,tij,tj->", r0, A, r0); a_rg = torch.einsum("ti,tij,tj->", r0, A, g)
    a_gg = torch.einsum("ti,tij,tj->", g, A, g)
    alpha = torch.clamp(-a_rg / a_gg.clamp_min(1e-12), min=0.)
    res = a_rr + 2 * alpha * a_rg + alpha ** 2 * a_gg
    return float((a_rr + 2 * a_rg + a_gg) / a_rr), float(1 - res / a_rr), float(alpha)


def a_with_stance(geom, kkt, M, frames, st, eps=1e-4):
    """kkt.KKT's projection A built with given stance flags st [n, 2] (here: the forward solve's, from D0)."""
    from cat_mjlab.pfv2.kkt import contact_jacobian
    Jp = kkt.F[:, :3 * kkt.feat.n_pts]
    W = torch.einsum("tki,tkj->tij", Jp, Jp) + eps * torch.eye(35)
    Wi = torch.linalg.inv(W)
    Jc = contact_jacobian(geom, M[frames], st)
    G = Jc @ Wi @ Jc.transpose(1, 2)
    A = Wi - Wi @ Jc.transpose(1, 2) @ torch.linalg.pinv(G, hermitian=True) @ Jc @ Wi
    return 0.5 * (A + A.transpose(1, 2))


def consistency(geom, feat, kkt, M, D0, frames, grads, gq_sets, st_fwd, Q):
    """Section 5: the inverse residual made consistent with the forward functional, term by term.
    r0_SG = kkt.r0 (Savitzky-Golay acceleration form), r0_FD = grad(j0_fwd) / dt (the forward's central-difference
    velocity form), both = Jp^T Q (p - p0) - Jp^T R (a - a0); A_inv = kkt.A (stance from M), A_fwd = the same projection
    with the forward solve's stance flags (from D0). Norms are A-norms relative to |r0_SG|_A_inv."""
    f = torch.as_tensor(frames)
    Jp = kkt.F[:, :3 * feat.n_pts]
    with torch.no_grad():
        pM = feat.points(feat(torch.as_tensor(M, dtype=torch.float32)))
        p0 = feat.points(feat(torch.as_tensor(D0, dtype=torch.float32)))
    qpart = torch.einsum("tki,tk->ti", Jp, (Q * (pM - p0))[f].reshape(len(frames), -1))
    r0_sg, r0_fd = kkt.r0, grads["j0"][f] / DT
    A_i, A_f = kkt.A, a_with_stance(geom, kkt, M, frames, st_fwd[frames])
    base = anorm2(r0_sg, A_i) ** 0.5
    nrm = lambda x, A: max(anorm2(x, A), 0.) ** 0.5 / base          # rounding can give a tiny negative square
    mags = dict(r0_SG_Ainv=1.0, r0_SG_Afwd=nrm(r0_sg, A_f), r0_FD_Ainv=nrm(r0_fd, A_i), r0_FD_Afwd=nrm(r0_fd, A_f),
                Q_part_Afwd=nrm(qpart, A_f), accel_part_SG_Afwd=nrm(qpart - r0_sg, A_f),
                accel_part_FD_Afwd=nrm(qpart - r0_fd, A_f), accel_SG_minus_FD_Afwd=nrm(r0_fd - r0_sg, A_f),
                force_true_Afwd=nrm(gq_sets["true"], A_f),
                contact_grad_Afwd=nrm(grads["con"][f] / DT, A_f), contact_grad_Ainv=nrm(grads["con"][f] / DT, A_i),
                total_grad_Afwd=nrm(grads["total"][f] / DT, A_f),
                contact_grad_Afwd_raw_sq=anorm2(grads["con"][f] / DT, A_f) / base ** 2,
                euclid_contact_grad=float((grads["con"][f] / DT).norm()), euclid_r0_FD=float(r0_fd.norm()),
                euclid_r0_SG=float(r0_sg.norm()))
    tabs = {}
    for lab, r0, A in (("SG_Ainv", r0_sg, A_i), ("SG_Afwd", r0_sg, A_f), ("FD_Ainv", r0_fd, A_i), ("FD_Afwd", r0_fd, A_f)):
        tabs[lab] = {n: dict(zip(("resid", "r2", "alpha"), resid_r2(r0, gq, A))) for n, gq in gq_sets.items() if n != "none"}
    return mags, tabs


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bank = pickle.load(open(V2 / "gait_bank_v2.pkl", "rb"))
    null = sig.Null.from_dict(json.load(open(V2 / "null.json")))
    ctx = run.Ctx(bank=bank, null=null)
    hp = dict(run.HP)
    g, feat = ctx.g, ctx.feat
    # the unit script's cycle choice (pfv2_unit.main, rng 0) and case (a)
    rng = np.random.default_rng(0)
    typical = [c for c in bank if 1.0 <= c["speed_path"] <= 1.4]
    cyc = typical[int(rng.integers(len(typical)))]
    D0 = sc_mod.straight_walk(ctx.kin, cyc, T=250)
    truth = sc_mod.beam(x=2.5, z_bottom=1.05)
    cache = V2 / "unit_cache" / f"duck_{cyc['src']['clip']}_{cyc['src']['frames'][0]}_Q{hp['Q']}_t{hp['tau_a']}.npz"
    z_ = np.load(cache, allow_pickle=True)
    M = z_["M"].astype(np.float64); flog = z_["log"].item()
    # Dst exactly as run_window builds it for window "unit_a"
    fM = ctx.kin.feats(M)
    ds = motion.default_set(ctx.kin, M, bank, np.random.default_rng(motion.seed_of("unit_a")), lam_bend=hp["lam_bend"],
                            take=cyc["take"], fM=fM)
    Dst = ds["Ds"][ds["k_star"]]
    frames = np.arange(0, len(M), run.FSTEP)
    floor = float(np.median(ctx.kin.stance_sole(M)))
    beam_f = np.abs(M[frames, 0] - 2.5) < 0.6
    rho = hp["rho1"]
    sets = [("none", []), ("true", truth)] + [(n, b) for n, b in perturb(truth, "beam") if n != "none"]
    bod = Body(g, upsample(M))
    mclear = {n: (float(bod.sep(b)[0].min()) if b else 9.) for n, b in sets}
    out = dict(cycle=cyc["src"], take=cyc["take"], dst_cycle=ds["cycle"]["src"], k_star=int(ds["k_star"]),
               frames=len(frames), beam_frames=int(beam_f.sum()), Q=hp["Q"], tau_a=hp["tau_a"], rho=rho,
               mclear_100hz=mclear, q0={})
    kts = {}
    gq_sets = {}
    for qname, q0 in (("Dst", Dst), ("D0", D0)):
        kkt = KKT(g, feat, M, q0, Q=hp["Q"], tau_a=hp["tau_a"], floor=floor, frames=frames)
        kt = KKTTerm(g, feat, kkt, ctx.sw.world(M))
        kts[qname] = (kkt, kt)
        A, r0 = kkt.A, kkt.r0
        bm = torch.as_tensor(beam_f)
        c0w, c0b = anorm2(r0, A), anorm2(r0[bm], A[bm])
        rows = []
        for n, bb in sets:
            if bb:
                c, R, h = sc_mod.boxes_tensors(bb)
                gq = kt.gq(c, R, h, torch.ones(len(c)), torch.zeros(len(c), dtype=torch.long), 1, rho, rho + 0.25)[0].detach()
            else:
                gq = torch.zeros_like(r0)
            gq_sets[n] = gq                                       # depends on M only, not on q0
            r = r0 + gq
            r2w, aw = kkt.r2(gq)
            r2b, ab = kkt.r2(gq, frames_mask=beam_f)
            rows.append(dict(name=n, m_clear=mclear[n], resid_window=anorm2(r, A) / c0w, r2_window=r2w if bb else 0.,
                             alpha_window=aw if bb else 0., resid_beam=anorm2(r[bm], A[bm]) / c0b,
                             r2_beam=r2b if bb else 0., alpha_beam=ab if bb else 0.))
        feas = [x for x in rows[2:] if x["m_clear"] >= 0]
        tr = rows[1]
        c, R, h = sc_mod.boxes_tensors(truth)
        gqt = kt.gq(c, R, h, torch.ones(len(c)), torch.zeros(len(c), dtype=torch.long), 1, rho, rho + 0.25)[0].detach()
        mag = dict(r0_euclid_window=float(r0.norm()), r0_euclid_beam=float(r0[bm].norm()),
                   r0_A_window=c0w ** 0.5, r0_A_beam=c0b ** 0.5,
                   force_true_euclid_window=float(gqt.norm()), force_true_euclid_beam=float(gqt[bm].norm()),
                   force_true_A_window=anorm2(gqt, A) ** 0.5, force_true_A_beam=anorm2(gqt[bm], A[bm]) ** 0.5,
                   share_r0_A_on_beam_frames=c0b / c0w)
        win = dict(truth_best_resid_window=all(tr["resid_window"] <= x["resid_window"] for x in feas),
                   truth_best_r2_window=all(tr["r2_window"] >= x["r2_window"] for x in feas),
                   truth_best_resid_beam=all(tr["resid_beam"] <= x["resid_beam"] for x in feas),
                   truth_best_r2_beam=all(tr["r2_beam"] >= x["r2_beam"] for x in feas),
                   feasible_perturbations=[x["name"] for x in feas])
        out["q0"][qname] = dict(rows=rows, magnitudes=mag, truth_wins=win)
        print(qname, json.dumps(mag), json.dumps(win), flush=True)
        for x in rows:
            print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()}, flush=True)
    # ---- 3. forward functional terms at M, and the split of the inverse residual with D0
    kkt, kt = kts["D0"]
    fargs = dict(Q=hp["Q"], tau_a=hp["tau_a"], rho=rho, margin=hp["margin"])
    vals, grads, extra = fwd_terms(g, feat, D0, M, truth, **fargs)
    f = torch.as_tensor(frames)
    bm = torch.as_tensor(beam_f)
    gn = {k: dict(all_frames=float(v_.norm()), opt_frames=float(v_[f].norm()), beam_frames=float(v_[f][bm].norm()))
          for k, v_ in grads.items()}
    c, R, h = sc_mod.boxes_tensors(truth)
    gqt = kt.gq(c, R, h, torch.ones(len(c)), torch.zeros(len(c), dtype=torch.long), 1, rho, rho + 0.25)[0].detach()
    r_inv = kkt.r0 + gqt
    pieces = dict(accel_mismatch=kkt.r0 - grads["j0"][f] / DT, nonconverged=grads["total"][f] / DT,
                  barrier=-grads["bar"][f] / DT, contact=-grads["con"][f] / DT, joint_limits=-grads["jl"][f] / DT,
                  floor=-grads["fl"][f] / DT)
    recon = sum(pieces.values())
    c0 = anorm2(kkt.r0, kkt.A)
    split = {k: dict(A2_over_c0_window=anorm2(v_, kkt.A) / c0,
                     A2_over_c0_beam=anorm2(v_[bm], kkt.A[bm]) / c0,
                     euclid_window=float(v_.norm()))
             for k, v_ in pieces.items()}
    st_inv = kkt.stance[frames]; st_fwd = extra["stance_fwd"][frames]
    fwd = dict(values_at_M=vals, cached_log_last=flog["last"], smin_at_M=extra["smin"], n_barrier_active_pairs=extra["n_bar_active"],
               grad_norms_at_M=gn,
               pot_force_vs_kktterm=dict(rel_err=float((grads["pot"][f] / DT - gqt).norm() / gqt.norm().clamp_min(1e-12)),
                                         norm_pot_over_dt=float((grads["pot"][f] / DT).norm()), norm_kktterm=float(gqt.norm())),
               inverse_residual_D0_truth=anorm2(r_inv, kkt.A) / c0,
               split=split, split_reconstruction_err=float((recon - r_inv).norm() / r_inv.norm()),
               stance_mismatch_opt_frames=int((st_inv != st_fwd).sum()), stance_frames_inv=int(st_inv.sum()),
               stance_frames_fwd=int(st_fwd.sum()))
    # ---- 4. convergence: cold start vs M; and a re-solve from M
    v0_, g0_, e0_ = fwd_terms(g, feat, D0, D0, truth, **fargs)
    fwd["cold_start"] = dict(values=v0_, total_grad_norm=float(g0_["total"].norm()), smin=e0_["smin"])
    fwd["total_grad_norm_at_M"] = float(grads["total"].norm())
    d_star = delta_from(D0, M)
    rec_err = float((qpos_of(torch.as_tensor(D0, dtype=torch.float32), d_star).double()
                     - torch.as_tensor(M)).abs().max())
    t1 = time.time()
    M2, log2, _ = sc_mod.forward_solve(g, D0, truth, iters=3 * ITERS, delta0=d_star, return_delta=True, **fargs)
    v2_, g2_, e2_ = fwd_terms(g, feat, D0, M2, truth, **fargs)
    fwd["resolve_from_M"] = dict(delta_reconstruction_err=rec_err, iters=3 * ITERS, seconds=time.time() - t1,
                                 L_at_M=sum(vals.values()), L_after=sum(v2_.values()), values_after=v2_,
                                 total_grad_norm_after=float(g2_["total"].norm()),
                                 max_abs_dq_root_xyz=float(np.abs(M2[:, :3] - M[:, :3]).max()),
                                 max_abs_dq_hinges=float(np.abs(M2[:, 7:] - M[:, 7:]).max()), smin_after=e2_["smin"])
    # inverse residual on the re-solved motion with D0 (does more convergence change the answer?)
    kk2 = KKT(g, feat, M2, D0, Q=hp["Q"], tau_a=hp["tau_a"], floor=float(np.median(ctx.kin.stance_sole(M2))), frames=frames)
    kt2 = KKTTerm(g, feat, kk2, ctx.sw.world(M2))
    fwd["resolve_from_M"]["truth_resid_D0"] = kt2.residual_boxes(truth, rho)
    fwd["resolve_from_M"]["truth_r2_D0"] = kt2.r2_boxes(truth, rho)
    # ---- 5. consistency: forward discretisation of J0 and forward stance flags, at M and at the re-solved M2
    mags, tabs = consistency(g, feat, kkt, M, D0, frames, grads, gq_sets, extra["stance_fwd"], hp["Q"])
    c_, R_, h_ = sc_mod.boxes_tensors(truth)
    gq2 = {"true": kt2.gq(c_, R_, h_, torch.ones(len(c_)), torch.zeros(len(c_), dtype=torch.long), 1, rho,
                          rho + 0.25)[0].detach()}
    mags2, tabs2 = consistency(g, feat, kk2, M2, D0, frames, g2_, gq2, e2_["stance_fwd"], hp["Q"])
    out["consistency"] = dict(at_M=dict(magnitudes=mags, tables=tabs), at_M2=dict(magnitudes=mags2, tables=tabs2))
    print("consistency M", json.dumps(mags), flush=True)
    for lab, t in tabs.items():
        tr = t["true"]; feas = [n for n in t if n != "true" and mclear[n] >= 0]
        print("  ", lab, "true", {k: round(v, 4) for k, v in tr.items()},
              "beats feasible on resid:", all(tr["resid"] <= t[n]["resid"] for n in feas),
              "on r2:", all(tr["r2"] >= t[n]["r2"] for n in feas), flush=True)
    print("consistency M2", json.dumps(mags2), json.dumps(tabs2), flush=True)
    out["forward"] = fwd
    out["seconds"] = time.time() - t0
    json.dump(out, open(OUT / "diag_q0.json", "w"), indent=1, default=float)
    print(json.dumps({k: v_ for k, v_ in fwd.items() if k not in ("grad_norms_at_M", "split")}, indent=1, default=float))
    print(json.dumps(fwd["grad_norms_at_M"], indent=1))
    print(json.dumps(fwd["split"], indent=1))


if __name__ == "__main__":
    main()
