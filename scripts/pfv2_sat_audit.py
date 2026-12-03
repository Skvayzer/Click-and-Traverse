#!/usr/bin/env python3
"""Parent condition Q2(b) (2026-12-03): how often the separating-axis value used for the 11 body boxes is set by an
edge-edge cross axis on real windows, and how far it is from the exact distance there.

5 TRAIN COS windows (scenes_v2, distinct families). For each: M at 100 Hz, the 11 body-box proxies vs the scene's
main boxes, both (i) the PF v2 MAP scene (run.run_window with gait_bank_v2 and the null) and (ii) the old COS scene.
Active pairs: SAT value u < rho (0.25 m). Reported: share of active pairs whose maximal axis is an edge-edge cross axis;
on a sample of separated active pairs (u > 0), exact distance by dense surface sampling (geom.box_box_exact_sampled,
n = 40 per face edge) and the gap exact - SAT (SAT is a lower bound when apart). Flag: gap > 2 cm on > 10 % of pairs.

  python scripts/pfv2_sat_audit.py  -> ~/nat_data/pfgen/v2/sat_audit.json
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
NAT = Path.home() / "nat_data"
V2 = NAT / "pfgen/v2"

from cat_mjlab.cos.synth import upsample  # noqa: E402
from cat_mjlab.pfv2 import geom as G, motion, run, sig  # noqa: E402
from cat_mjlab.pfv2.explain import boxes_t  # noqa: E402

FAMILIES = ("duck", "detour", "sideways", "arms_raised", "high_step")
RHO = 0.25


def pick(n_per=1, seed=0):
    rng = np.random.default_rng(seed)
    by = {f: [] for f in FAMILIES}
    for src in ("amass_gmr", "ember", "lafan1", "phuma_full"):
        for l in open(NAT / "scenes_v2" / src / "scenes.jsonl"):
            d = json.loads(l)
            if d["family"] in by and motion.split_of(motion.take_of(d["clip"])) == "train" and d.get("verified"):
                d["_src"] = src
                by[d["family"]].append(d)
    return [by[f][int(rng.integers(len(by[f])))] for f in FAMILIES if by[f]]


def pairs_stats(geom, M, boxes, rng, n_sample=1500):
    # structure boxes: main elements and their supports (PF v2 emits supports as role "support" since the review fixes;
    # COS scenes always did)
    main = [b for b in boxes if b.get("role") in ("main", "support")]
    if not main:
        return None
    qu = torch.as_tensor(upsample(M), dtype=torch.float32)
    world, _ = geom.primitives(qu)
    ids = geom.compiled["indices"]["box"]
    hb = geom.compiled["half_sizes"][ids].float()
    cb = world["centers"][:, ids]; Rb = world["rotations"][:, ids]                       # [T, 11, ...]
    c, R, h = boxes_t(main)
    T, S, K = cb.shape[0], cb.shape[1], len(c)
    args = (cb[:, :, None].expand(T, S, K, 3), Rb[:, :, None].expand(T, S, K, 3, 3), hb[None, :, None].expand(T, S, K, 3),
            c[None, None].expand(T, S, K, 3), R[None, None].expand(T, S, K, 3, 3), h[None, None].expand(T, S, K, 3))
    with torch.no_grad():
        f1, f2, cr = G.box_box_sat_axes(*args)
    u = torch.maximum(torch.maximum(f1, f2), cr)
    act = u < RHO
    n_act = int(act.sum())
    if not n_act:
        return dict(active=0)
    edge = (cr >= torch.maximum(f1, f2)) & act
    sep = act & (u > 0)
    idx = torch.nonzero(sep, as_tuple=False)
    if len(idx) > n_sample:
        idx = idx[torch.as_tensor(rng.choice(len(idx), n_sample, replace=False))]
    gaps = []
    with torch.no_grad():
        for a in range(0, len(idx), 64):
            t, s, k = idx[a:a + 64].T
            ex = G.box_box_exact_sampled(cb[t, s], Rb[t, s], hb[s], c[k], R[k], h[k])
            gaps.append(ex - u[t, s, k])
    gaps = torch.cat(gaps).numpy() if gaps else np.zeros(0)
    e_idx = edge[idx[:, 0], idx[:, 1], idx[:, 2]].numpy() if len(idx) else np.zeros(0, bool)
    return dict(active=n_act, edge_share=float(edge.sum()) / n_act, separated_sampled=int(len(idx)),
                gap_max=float(gaps.max()) if len(gaps) else 0., gap_p99=float(np.percentile(gaps, 99)) if len(gaps) else 0.,
                gap_gt2cm_share=float((gaps > 0.02).mean()) if len(gaps) else 0.,
                gap_max_edge=float(gaps[e_idx].max()) if e_idx.any() else 0.,
                gap_max_face=float(gaps[~e_idx].max()) if (~e_idx).any() else 0., min_gap=float(gaps.min()) if len(gaps) else 0.)


def summarize(out):
    """Shares weighted by ACTIVE pairs (the parent's criterion: '> 10 % of active pairs'); each window's sampled
    separated pairs stand for its active pairs. The sample-weighted share is kept for reference."""
    def agg(ps):
        tot = sum(p["active"] for p in ps)
        if not tot:
            return dict(active_pairs=0)
        return dict(active_pairs=tot, edge_share=sum(p["edge_share"] * p["active"] for p in ps) / tot,
                    gap_max=max(p["gap_max"] for p in ps),
                    gap_gt2cm_share=sum(p["gap_gt2cm_share"] * p["active"] for p in ps) / tot,
                    gap_gt2cm_share_sample_weighted=sum(p["gap_gt2cm_share"] * p["separated_sampled"] for p in ps)
                    / max(sum(p["separated_sampled"] for p in ps), 1))
    pick_ = lambda keys: [r[k] for r in out for k in keys if r[k] and r[k].get("active")]
    summ = dict(windows=len(out), **agg(pick_(("pf", "cos"))), pf_only=agg(pick_(("pf",))), cos_only=agg(pick_(("cos",))))
    summ["flag_parent"] = bool(summ.get("gap_gt2cm_share", 0.) > 0.10)
    return summ


def main():
    if "--summary-only" in sys.argv:                       # recompute the summary from the stored rows
        d = json.load(open(V2 / "sat_audit.json"))
        d["summary"] = summarize(d["rows"])
        json.dump(d, open(V2 / "sat_audit.json", "w"), indent=1)
        print(json.dumps(d["summary"], indent=1))
        return
    torch.set_num_threads(4)
    bank = pickle.load(open(V2 / "gait_bank_v2.pkl", "rb"))
    null = sig.Null.from_dict(json.load(open(V2 / "null.json")))
    ctx = run.Ctx(bank=bank, null=null)
    rng = np.random.default_rng(0)
    out = []
    for d in pick():
        M = np.load(NAT / "scenes_v2" / d["_src"] / "motions" / f"{d['window']}.npz")["M"].astype(np.float64)
        rec, _ = run.run_window(ctx, M, d["window"], take=motion.take_of(d["clip"]))
        row = dict(window=d["window"], family=d["family"], pf_outcome=rec["outcome"],
                   pf=pairs_stats(ctx.g, M, rec["map"]["boxes"], rng) if "map" in rec else None,
                   cos=pairs_stats(ctx.g, M, d["boxes"], rng))
        out.append(row)
        print(json.dumps(row), flush=True)
    summ = summarize(out)
    json.dump(dict(rows=out, summary=summ), open(V2 / "sat_audit.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
