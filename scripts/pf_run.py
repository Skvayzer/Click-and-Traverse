#!/usr/bin/env python3
"""Run PF-inverse placement on a window set and score both generators on the same counterfactuals.

  python scripts/pf_run.py --set ~/nat_data/pfgen/sets/tune.jsonl --out ~/nat_data/pfgen/runs/tune --jobs 12 [--hp k=v,...]

Per window (one JSON line in OUT/results.jsonl): PF status (EMPTY / REJECT / FAIL / SCENE), unexplained-deviation score,
the counterfactuals (region, dev, e, significant, |B_q|), runtime, the PF boxes and their metrics, and the metrics of up to
6 old COS scenes of the window (cleaned v3B scenes; boxes and stored D from the scene record / motion npz).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
NAT = Path.home() / "nat_data"
V3B = NAT / "natural/v3B/scenes_v3"
G = SW = BANK = HPX = OLD = None


def seed_of(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def old_scenes():
    out = {}
    for f in sorted(V3B.glob("*/scenes.jsonl")):
        if f.parent.name == "walks":
            continue
        for l in open(f):
            s = json.loads(l); out[s["scene"]] = s
    return out


def init(hp):
    global G, SW, BANK, HPX, OLD
    import torch
    torch.set_num_threads(1)
    from cat_mjlab.exact_geometry import ExactGeometry
    from cat_mjlab.cos import pf_inverse as pf
    G = ExactGeometry(); SW = pf.Sweeper(G)
    BANK = pickle.load(open(NAT / "gait_bank_v1.pkl", "rb"))
    HPX = dict(pf.HP); HPX.update(hp)
    OLD = old_scenes()


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def one(w):
    from cat_mjlab.cos import pf_inverse as pf
    from cat_mjlab.cos.synth import Body
    d = np.load(w["npz"])
    M = d["M"].astype(np.float64)
    rng = np.random.default_rng(seed_of(w["window"]))
    t0 = time.time()
    try:
        r = pf.generate(G, SW, M, BANK, rng, HPX)
    except Exception as e:                                    # keep the batch alive, record the failure
        return dict(window=w["window"], group=w["group"], family=w["family"], take=w["take"], split=w["split"],
                    status="ERROR", error=repr(e))
    gen_s = time.time() - t0
    ctx = r["ctx"]
    rec = dict(window=w["window"], group=w["group"], family=w["family"], take=w["take"], split=w["split"],
               source=w.get("source"), T=len(M), status=r["status"], u=r["u"], seconds=gen_s, path=ctx.ptype,
               k_star=ctx.k_star,
               cf=[dict(name=q["name"], region=q["region"], kind=q["kind"], dev=q["dev"], e=q["e"], sig=q["significant"],
                        B=int(len(q["B"]))) for q in ctx.Q],
               unexplained=r["unexplained"], u_final=r.get("u_final"))
    MB = Body(G, M); QB = {}
    if r["boxes"]:
        rec["pf_boxes"] = r["boxes"]
        rec["pf_verify"] = r.get("verify")
        rec["pf"] = pf.evaluate_scene(G, ctx, r["boxes"], ctx.Ds[ctx.k_star], MB=MB, QB=QB, hp=HPX)
    if r["s1"] is not None:
        rec["field"] = dict(active=int((r["s1"]["w"] > 1e-6).sum()), candidates=int(len(r["s1"]["C"])),
                            n_rows=len(r["s1"]["E"]), comps=[dict(weight=c["weight"], covers=c["covers"], n=len(c["comp"]),
                                                                  fit=c.get("fit")) for c in r["comps"]])
    # old COS scenes of this window (cos group only), scored on the same counterfactuals
    if w["group"] == "cos":
        Dold = d["D"].astype(np.float64) if "D" in d.files else None
        if r["boxes"] and Dold is not None:                     # non-circular check: does the new scene stop OLD's D?
            from cat_mjlab.cos.synth import verify
            v = verify(G, M, Dold, r["boxes"])
            rec["pf_vs_oldD"] = dict(eq3=bool(v["ok"]), eq3_pen=bool(v["ok_pen"]), d_main=v["d_main"])
        olds = []
        for sid in w["scenes"][:6]:
            s = OLD.get(sid)
            if s is None:
                continue
            m = pf.evaluate_scene(G, ctx, s["boxes"], Dold, MB=MB, QB=QB, hp=HPX)
            m["scene"] = sid; m["family"] = s["family"]; m["kinds"] = s.get("kinds")
            olds.append(m)
        rec["old"] = olds
        rec["n_old_total"] = len(w["scenes"])
    rec["seconds_total"] = time.time() - t0
    return jsonable(rec)


def parse_hp(s):
    out = {}
    for kv in filter(None, s.split(";")):
        k, v = kv.split("=", 1)
        out[k.strip()] = ast.literal_eval(v.strip())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--hp", default="", help="overrides, e.g. \"mu=0.02;u_max=0.6\"")
    ap.add_argument("--limit", type=int); ap.add_argument("--groups", default="")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    W = [json.loads(l) for l in open(a.set)]
    if a.groups:
        W = [w for w in W if w["group"] in a.groups.split(",")]
    W = W[: a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    hp = parse_hp(a.hp)
    json.dump(dict(set=a.set, hp=hp, n=len(W)), open(out / "run.json", "w"), indent=1)
    import multiprocessing as mp
    t = time.time(); n = 0
    with mp.get_context("fork").Pool(a.jobs, initializer=init, initargs=(hp,)) as pool, open(out / "results.jsonl", "w") as fo:
        for rec in pool.imap_unordered(one, W, chunksize=1):
            fo.write(json.dumps(rec) + "\n"); fo.flush(); n += 1
            if n % 20 == 0 or n == len(W):
                print(f"{n}/{len(W)} {time.time() - t:.0f}s", flush=True)
    print(f"RUN DONE {n} windows {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
