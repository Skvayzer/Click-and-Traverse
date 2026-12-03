#!/usr/bin/env python3
"""Step-1 unit checks of PF v2 (docs/cos_pf_v2.md), each through the full window pipeline (run.run_window) with
gait_bank_v2 and the walking null:

  (a) beam duck    M = forward optimal-control solution (synth_cases.forward_solve: same J0 / Phi as the inverse
                   problem) of a straight walk under a beam (2-post bridge, slab bottom 1.05 m)
                   PASS: outcome OK and the MAP scene's main structures are exactly one overhead slab over the beam's
                   x-range with its bottom within 10 cm of 1.05 m
  (b) pillar       M = the straight walk re-placed along a 0.6 m leave-and-return detour around a pillar on the line
                   PASS: outcome OK and a grounded main box stands on the straight line (|y| <= 0.1 m) near the
                   pillar (x in [2.0, 3.0]), no overhead structure
  (c) straight     a straight walk with another person's cycle, and held-out real TRAIN straight walks (not in the
                   null) -> PASS: EMPTY
  (d) clap         the straight walk with both arms clapping in front of the chest at 1 Hz -> PASS: REJECT
  (e) true vs perturbed  on (a) and (b): Fix-4 / F3 NLL (and M clearance) of the true boxes vs shifted / scaled /
                   removed boxes on the same Terms; PASS: the true boxes have the lowest NLL among boxes that M clears.
                   (KKT comparison added when the F2 residual is wired in.)

  python scripts/pfv2_unit.py --cases a,b,c,d,e [--walks 10]  -> ~/nat_data/pfgen/v2/unit/{results.json, *.png, *.npz}
"""
from __future__ import annotations

import argparse
import copy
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
OUT = V2 / "unit"

from cat_mjlab.pfv2 import explain as ex_mod, motion, run, sig, stage2, synth_cases as sc_mod  # noqa: E402
from cat_mjlab.pfv2.kkt import KKT, j0  # noqa: E402
from cat_mjlab.pfv2.kktterm import KKTTerm  # noqa: E402
from cat_mjlab.cos.synth import Body, upsample  # noqa: E402


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if torch.is_tensor(x):
        return x.tolist()
    return x


def main_boxes(rec):
    if "map" not in rec:
        return []
    return [b for b in rec["map"]["boxes"] if b.get("role") in ("main", "support")]


def bottom(b):
    return b["center"][2] - b["half"][2]


def footprint(b):
    c, h, yaw = np.asarray(b["center"]), np.asarray(b["half"]), b.get("yaw", 0.)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return (R @ (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * h[:2]).T).T + c[:2]


def structures(rec):
    """Main structures of the MAP scene: (kind, slab/box) - supports listed with their structure."""
    out = {}
    for b in main_boxes(rec):
        out.setdefault(b.get("structure", id(b)), []).append(b)
    return list(out.values())


# ------------------------------------------------------------------------------------------------ checks
def check_a(rec, truth):
    st = structures(rec)
    slab_t = truth[0]
    over = [s for s in st if any(not b.get("support") and bottom(b) > 0.5 for b in s)]
    ground = [s for s in st if s not in over]
    info = dict(outcome=rec["outcome"], n_structures=len(st), n_overhead=len(over), n_grounded=len(ground))
    if len(over) == 1:
        slab = [b for b in over[0] if not b.get("support") and bottom(b) > 0.5][0]
        fx = footprint(slab)[:, 0]
        tx = footprint(slab_t)[:, 0]
        info.update(slab_bottom=bottom(slab), true_bottom=bottom(slab_t), bottom_err=bottom(slab) - bottom(slab_t),
                    slab_x=[float(fx.min()), float(fx.max())], true_x=[float(tx.min()), float(tx.max())],
                    x_overlap=bool(fx.max() >= tx.min() - 0.3 and fx.min() <= tx.max() + 0.3))
    info["geometric_pass"] = bool("map" in rec and len(over) == 1 and not ground and abs(info.get("bottom_err", 9)) <= 0.10
                                  and info.get("x_overlap", False))
    info["pass"] = bool(rec["outcome"] == "OK" and info["geometric_pass"])
    return info


def check_b(rec, truth):
    st = structures(rec)
    over = [s for s in st if any(not b.get("support") and bottom(b) > 0.5 for b in s)]
    on_line = []
    for s in st:
        for b in s:
            if bottom(b) > 0.05:
                continue
            fp = footprint(b)
            xs = np.linspace(2.0, 3.0, 41)
            from matplotlib.path import Path as MPath
            inside = MPath(fp).contains_points(np.stack([xs, np.zeros_like(xs)], 1)) \
                | MPath(fp).contains_points(np.stack([xs, np.full_like(xs, 0.1)], 1)) \
                | MPath(fp).contains_points(np.stack([xs, np.full_like(xs, -0.1)], 1))
            if inside.any():
                on_line.append(dict(center=b["center"], half=b["half"], yaw=b["yaw"]))
    info = dict(outcome=rec["outcome"], n_structures=len(st), n_overhead=len(over), grounded_on_line=on_line)
    info["geometric_pass"] = bool("map" in rec and on_line and not over)          # a box on the path, nothing overhead
    info["pass"] = bool(rec["outcome"] == "OK" and info["geometric_pass"])
    return info


# ------------------------------------------------------------------------------------------------ (e)
def nll_at(T_, boxes, hp, rho):
    return stage2.nll_boxes(T_, boxes, hp, rho)


def perturb(boxes, kind):
    out = []
    main = [i for i, b in enumerate(boxes) if not b.get("support")]
    i = main[0]

    def mod(f, name):
        bb = copy.deepcopy(boxes); f(bb[i]); out.append((name, bb))
    if kind == "beam":
        for dz in (-0.10, -0.05, 0.05, 0.10, 0.20):
            mod(lambda b, dz=dz: b["center"].__setitem__(2, b["center"][2] + dz), f"z{dz:+.2f}")
        for dx in (-0.30, -0.15, 0.15, 0.30):
            mod(lambda b, dx=dx: b["center"].__setitem__(0, b["center"][0] + dx), f"x{dx:+.2f}")
        for s in (0.5, 2.0):
            mod(lambda b, s=s: b["half"].__setitem__(0, b["half"][0] * s), f"depth*{s}")
    else:
        for dx in (-0.2, -0.1, 0.1, 0.2):
            mod(lambda b, dx=dx: b["center"].__setitem__(0, b["center"][0] + dx), f"x{dx:+.2f}")
        for dy in (-0.15, 0.15, 0.30):
            mod(lambda b, dy=dy: b["center"].__setitem__(1, b["center"][1] + dy), f"y{dy:+.2f}")
        for s in (0.6, 1.4):
            mod(lambda b, s=s: b["half"].__setitem__(slice(0, 2), [b["half"][0] * s, b["half"][1] * s]), f"half*{s}")
    out.append(("none", []))
    return out


def check_e(ctx, M, aux, truth, kind, hp):
    Qsig = [q for q in aux["Q"] if q.get("significant")]
    if not Qsig:
        return dict(pass_=False, note="no significant counterfactual")
    Dst = aux["ds"]["Ds"][aux["ds"]["k_star"]]
    J0s = {"M": j0(ctx.feat, M, Dst, hp["Q"], hp["tau_a"] ** 2 * hp["Q"])}
    for q in Qsig:
        J0s[q["name"]] = j0(ctx.feat, q["q"], Dst, hp["Q"], hp["tau_a"] ** 2 * hp["Q"])
    frames = np.arange(0, len(M), run.FSTEP)
    T_ = stage2.Terms(ctx.g, ctx.sw, M, aux["ds"]["Ds"], Qsig, J0s, frames, run.FSTEP * run.DT)
    floor = float(np.median(ctx.kin.stance_sole(M)))
    kkt = KKT(ctx.g, ctx.feat, M, Dst, Q=hp["Q"], tau_a=hp["tau_a"], floor=floor, frames=frames)
    kt = KKTTerm(ctx.g, ctx.feat, kkt, ctx.sw.world(M))

    def row(name, bb):
        r = dict(name=name, **nll_at(T_, bb, hp, hp["rho1"]))
        r["kkt_residual"] = kt.residual_boxes(bb, hp["rho1"])            # alpha = 1 (the boxes as given)
        r["r2_kkt"], r["alpha"] = kt.r2_boxes(bb, hp["rho1"]) if bb else (0., 0.)
        return r
    rows = [row("true", truth)] + [row(name, bb) for name, bb in perturb(truth, kind)]
    feas = [r for r in rows[1:] if r["m_clear"] >= 0]
    best_other = min(feas, key=lambda r: r["nll_fix4"]) if feas else None
    return dict(rows=rows, sig=[q["name"] for q in Qsig],
                pass_fix4=bool(best_other is None or rows[0]["nll_fix4"] <= best_other["nll_fix4"]),
                pass_f3=bool(not feas or rows[0]["nll_f3"] <= min(r["nll_f3"] for r in feas)),
                pass_kkt=bool(not feas or rows[0]["kkt_residual"] <= min(r["kkt_residual"] for r in feas)),
                pass_r2=bool(not feas or rows[0]["r2_kkt"] >= max(r["r2_kkt"] for r in feas)),
                best_other=best_other and best_other["name"])


# ------------------------------------------------------------------------------------------------ render
def render(ctx, M, rec, aux, truth, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pf_viz import draw_boxes
    D = aux["ds"]["Ds"][aux["ds"]["k_star"]]
    fig, axs = plt.subplots(2, 1, figsize=(10, 7.2), gridspec_kw=dict(height_ratios=[1, 1.1]))
    wM = ctx.sw.world(M); wD = ctx.sw.world(D)
    for ax, view in zip(axs, ("side", "top")):
        j = 2 if view == "side" else 1
        for w, col, a_ in ((wD, "#9db7d5", 0.35), (wM, "#4d4d4d", 0.55)):
            E = w["endpoints"].numpy(); C = w["centers"].numpy()
            for t in range(0, len(M), 12):
                for s in range(E.shape[1]):
                    if np.allclose(E[t, s, 0], E[t, s, 1]):
                        ax.plot(C[t, s, 0], C[t, s, j], ".", color=col, ms=2, alpha=a_)
                    else:
                        ax.plot(E[t, s, :, 0], E[t, s, :, j], "-", color=col, lw=1.0, alpha=a_)
        ax.plot([], [], "-", color="#4d4d4d", label="M (every 12th frame)")
        ax.plot([], [], "-", color="#9db7d5", label="D* default walk")
        if truth:
            draw_boxes(ax, truth, view, "#191919", ls="--", lw=1.4, fill_alpha=0.0, label="true obstacle")
        mb = rec.get("map", {}).get("boxes", [])
        if mb:
            draw_boxes(ax, mb, view, "#e0402b", lw=1.6, fill_alpha=0.15, label="inferred (MAP)", only=("main", "support"))
            draw_boxes(ax, mb, view, "#e0a02b", lw=0.8, fill_alpha=0.05, label="walls / distractors",
                       only=("wall", "distractor"))
        if view == "top":
            ax.plot(aux["ds"]["pbar"][:, 0], aux["ds"]["pbar"][:, 1], ":", color="#257de0", lw=1.2, label="elastic p̄*")
        x0, x1 = M[:, 0].min() - 0.5, M[:, 0].max() + 0.5
        ax.set_xlim(x0, x1)
        ax.set_ylim(0, 2.2) if view == "side" else ax.set_ylim(-1.8, 1.8)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)", fontsize=8); ax.set_ylabel("z (m)" if view == "side" else "y (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(("side view" if view == "side" else "top view"), fontsize=9, loc="left")
    axs[1].legend(fontsize=7, loc="upper left", ncol=3, frameon=False)
    sigs = [q["name"] for q in aux["Q"] if q.get("significant")]
    fig.suptitle(f"{title}  ->  {rec['outcome']}   significant: {', '.join(sigs) or 'none'}", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="a,b,c,d,e")
    ap.add_argument("--walks", type=int, default=10, help="held-out real TRAIN straight walks for (c)")
    ap.add_argument("--steps", type=int, default=0, help="override Stage-2 steps (debug only)")
    ap.add_argument("--bank", default=str(V2 / "gait_bank_v2.pkl"))
    ap.add_argument("--null", default=str(V2 / "null.json"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--lean", action="store_true", help="F2 KKT off (Neon's reduced variant), for comparison")
    ap.add_argument("--mode", default="map", choices=("map", "svgd"))
    a = ap.parse_args()
    torch.set_num_threads(4)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bank = pickle.load(open(a.bank, "rb"))
    null = sig.Null.from_dict(json.load(open(a.null)))
    ctx = run.Ctx(bank=bank, null=null)
    hp = dict(run.HP)
    if a.steps:
        hp["steps"] = a.steps
    if a.lean:
        hp["kkt"] = False
    cases = a.cases.split(",")
    rng = np.random.default_rng(0)
    typical = [c for c in bank if 1.0 <= c["speed_path"] <= 1.4]
    cyc = typical[int(rng.integers(len(typical)))]
    other = [c for c in typical if c["take"] != cyc["take"]]
    cyc2 = other[int(rng.integers(len(other)))]
    res = dict(cycle=cyc["src"], cycle_take=cyc["take"], cycle2=cyc2["src"], cycle2_take=cyc2["take"], hp=hp, cases={})
    synth = {}
    if "a" in cases or "e" in cases:
        D0 = sc_mod.straight_walk(ctx.kin, cyc, T=250)
        truth = sc_mod.beam(x=2.5, z_bottom=1.05)
        t = time.time()
        zs = list(np.arange(1.50, 1.05, -0.05)) + [1.05]                    # beam lowered from above the head
        cache = V2 / "unit_cache" / f"duck_{cyc['src']['clip']}_{cyc['src']['frames'][0]}_Q{hp['Q']}_t{hp['tau_a']}.npz"
        if cache.exists():                                                   # deterministic: reuse the forward solve
            z_ = np.load(cache, allow_pickle=True); M = z_["M"]; log = z_["log"].item()
        else:
            M, log = sc_mod.forward_solve_cont(ctx.g, D0, [sc_mod.beam(x=2.5, z_bottom=float(z)) for z in zs], Q=hp["Q"],
                                               tau_a=hp["tau_a"], rho=hp["rho1"], margin=hp["margin"])
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, M=M, log=np.array(log, dtype=object))
        fM = ctx.kin.feats(M); fD = ctx.kin.feats(D0)
        vx = np.gradient(M[:, 0], 0.02)
        under = np.abs(M[:, 0] - 2.5) < 0.6
        sanity = dict(max_vx=float(np.abs(vx).max()), D_vx=float(np.median(np.gradient(D0[:, 0], 0.02))),
                      top_min=float(fM["top_body"].min()), top_D=float(np.median(fD["top_body"])),
                      duck_frames=int((fM["top_body"] < fD["top_body"] - 0.10).sum()),
                      pelvis_z_min=float(M[:, 2].min()), m_clear=float(Body(ctx.g, M).sep(truth)[0].min()),
                      m_clear_100hz=float(Body(ctx.g, upsample(M)).sep(truth)[0].min()),
                      d_clear=float(Body(ctx.g, D0).sep(truth)[0].min()), frames_near_beam=int(under.sum()))
        synth["a"] = (M, truth, "beam", dict(forward=log, forward_s=time.time() - t, sanity=sanity))
        print("forward duck", json.dumps(sanity), flush=True)
    if "b" in cases or "e" in cases:
        synth["b"] = (sc_mod.detour_walk(ctx.kin, cyc, T=300), sc_mod.pillar(x=2.5), "pillar", {})
    if "c" in cases:
        synth["c"] = (sc_mod.straight_walk(ctx.kin, cyc2, T=250), [], None, {})
    if "d" in cases:
        synth["d"] = (sc_mod.clap_walk(sc_mod.straight_walk(ctx.kin, cyc2, T=250)), [], None, {})
    for k, (M, truth, kind, extra) in synth.items():
        t = time.time()
        rec, aux = run.run_window(ctx, M, f"unit_{k}", take=cyc["take"] if k in "abe" else cyc2["take"], hp=hp,
                                  mode=a.mode)
        np.savez_compressed(out / f"{k}.npz", M=M)
        info = dict(extra=extra, time_s=time.time() - t, outcome=rec["outcome"], fail=rec.get("fail"),
                    shrink=rec.get("shrink"), svgd=rec.get("svgd"), nll_empty=rec.get("nll_empty"),
                    sig=rec["sig"], stage1=rec.get("stage1"), map=rec.get("map"),
                    candidates=rec.get("candidates"), truth=truth)
        if k in "ab":
            # the same explanation / REJECT test applied to the TRUE obstacle (is the ground truth itself accepted?)
            Qs = [q for q in aux["Q"] if q.get("significant")]
            te = ex_mod.explain(ctx.g, ctx.sw, M, Qs, truth, hp["rho1"]) if Qs else None
            info["truth_explain"] = te and {kk: te[kk] for kk in ("c_bar", "c_bar_blocked", "align", "blocked_types",
                                                                  "sig_types", "reject", "reject_reasons")}
        if k == "a":
            info["check"] = check_a(rec, truth)
        elif k == "b":
            info["check"] = check_b(rec, truth)
        elif k == "c":
            info["check"] = dict(outcome=rec["outcome"], **{"pass": rec["outcome"] == "EMPTY"})
        elif k == "d":
            ex = rec.get("map", {}).get("explain") or {}
            info["check"] = dict(outcome=rec["outcome"], reject_reasons=ex.get("reject_reasons"), c_bar=ex.get("c_bar"),
                                 align=ex.get("align"), **{"pass": rec["outcome"] == "REJECT"})
        if "e" in cases and k in "ab":
            info["e"] = check_e(ctx, M, aux, truth, kind, hp)
            te = info.get("truth_explain")
            if te and hp["kkt"] and info["e"].get("rows"):          # the R2_KKT leg of the REJECT test on the TRUE boxes
                te["r2_kkt"] = info["e"]["rows"][0]["r2_kkt"]
                if te["r2_kkt"] < ex_mod.REJ["r2_min"] and "r2_kkt" not in te["reject_reasons"]:
                    te["reject_reasons"] = te["reject_reasons"] + ["r2_kkt"]; te["reject"] = True
        render(ctx, M, rec, aux, truth, out / f"unit_{k}.png",
               dict(a="(a) beam duck", b="(b) pillar detour", c="(c) straight walk", d="(d) arm clap")[k])
        res["cases"][k] = info
        print(k, json.dumps(jsonable(info.get("check")), indent=None), f"{time.time() - t:.0f}s", flush=True)
        json.dump(jsonable(res), open(out / "results.json", "w"), indent=1)
    if "c" in cases and a.walks:
        W = [json.loads(l) for l in open(V2 / "null_walks" / "windows.jsonl")]
        used = set(null.meta.get("windows", [])) if null.meta else set()
        held = [w for w in W if w["window"] not in used][:a.walks]
        rows = []
        for w in held:
            M = np.load(V2 / "null_walks" / "motions" / f"{w['window']}.npz")["M"].astype(np.float64)
            rec, aux = run.run_window(ctx, M, w["window"], take=w["take"], hp=hp, mode=a.mode)
            rows.append(dict(window=w["window"], outcome=rec["outcome"], p=rec["sig"]["p"],
                             significant=rec["sig"]["significant"]))
            print("  walk", w["window"], rec["outcome"], flush=True)
        res["cases"]["c_real"] = dict(rows=rows, n=len(rows), empty=sum(r["outcome"] == "EMPTY" for r in rows))
        json.dump(jsonable(res), open(out / "results.json", "w"), indent=1)
    print(json.dumps(jsonable({k: v.get("check") for k, v in res["cases"].items()}), indent=1))


if __name__ == "__main__":
    main()
