#!/usr/bin/env python3
"""PF v2 inputs (docs/cos_pf_v2.md, spec A and C).

  python scripts/pfv2_build.py bank  --jobs 11        -> ~/nat_data/pfgen/v2/gait_bank_v2.pkl (+ .json report)
  python scripts/pfv2_build.py walks --jobs 11        -> ~/nat_data/pfgen/v2/null_walks/{windows.jsonl, motions/*.npz}
  python scripts/pfv2_build.py null  --jobs 11        -> ~/nat_data/pfgen/v2/null.json

bank   TRAIN takes of the local motion library (sha1 split rule), v1 exclusions, cycles by the v1 rules (one cycle per
       walking stretch, stretches shuffled with seed 0, first 600 kept) + the Fix-1 QC as a pass condition; each cycle
       stores its take and path speed. gait_bank_v1.pkl is not touched.
walks  >= 200 genuinely straight TRAIN walk windows: clip name contains "walk", not turn|circle|backward|shuffle|moonwalk
       (nor the v1 exclusions); walking frames (pelvis speed > 0.3 m/s, top_body > 1.22 m, hands < 0.75 m) >= 95 %;
       geometric straightness: Savitzky-Golay heading range <= 30 deg (the gait bank's straightness rule), max lateral
       deviation from the chord <= 0.15 m, path / chord <= 1.05; window lengths drawn from the TRAIN scenes_v2
       window-length distribution; one window per take, plus second non-overlapping windows of some takes only to
       reach --target (250) windows;
       chord frame, C0-levelled (window p5 lowest foot point -> -1 cm).
null   the spec-C statistics of every null window (same Q(M) construction as any window, gait cycle never from the
       window's own take); arm Mahalanobis moments pooled over all null frames.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
NAT = Path.home() / "nat_data"
OUT = NAT / "pfgen/v2"
WALK = re.compile(r"walk", re.I)
KIN = None


def _init():
    global KIN
    import torch
    torch.set_num_threads(1)
    from cat_mjlab.pfv2.motion import Kin
    KIN = Kin()


# ------------------------------------------------------------------------------------------------------ bank
def _bank_clip(c):
    from cat_mjlab.pfv2 import motion
    q = motion.load_clip(c)
    f = KIN.feats(q)
    dz = motion.clip_floor(KIN, q, f)
    q[:, 2] += dz
    out = motion.cycles_of_clip(KIN, q, c["clip_id"])
    for x in out:
        x["take"] = c["take"]; x["source"] = Path(c["lib"]).name; x["dz_clip"] = dz
    return out


def cmd_bank(a):
    import multiprocessing as mp
    from cat_mjlab.pfv2 import motion
    clips = motion.library_clips("train")
    print(f"{len(clips)} TRAIN candidate clips", flush=True)
    t = time.time(); allc = []
    with mp.get_context("fork").Pool(a.jobs, initializer=_init) as pool:
        for k, out in enumerate(pool.imap_unordered(_bank_clip, clips, chunksize=8)):
            allc += out
            if k % 2000 == 0:
                print(f"{k}/{len(clips)} clips, {len(allc)} candidate cycles, {time.time() - t:.0f}s", flush=True)
    # v1 selection rule (cos/default_motion.build_gait_bank): one cycle per walking stretch, stretches shuffled with
    # seed 0, the first max_cycles that pass; v2 adds only the Fix-1 QC as a pass condition
    allc.sort(key=lambda c: (c["src"]["clip"], c["src"]["frames"]))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(allc))
    passed = [allc[i] for i in order if allc[i]["passed"]]
    by_take = collections.defaultdict(list)
    for c in passed:
        by_take[c["take"]].append(c)
    bank = passed[:a.max_cycles]
    fails = collections.Counter(r for c in allc for r in c["qc"]["fail"])
    arms = np.concatenate([c["joints"][:, 15:29] for c in bank], 0)
    rep = dict(clips=len(clips), candidates=len(allc), passed=len(passed), fail_reasons=dict(fails),
               takes_with_pass=len(by_take), bank=len(bank), bank_takes=len({c["take"] for c in bank}),
               per_source=dict(collections.Counter(c["source"] for c in bank)),
               speed_path=np.percentile([c["speed_path"] for c in bank], [0, 10, 50, 90, 100]).round(3).tolist(),
               neutral_arm_mean=arms.mean(0).round(4).tolist(), qc=dict(motion.QC))
    pickle.dump(bank, open(OUT / "gait_bank_v2.pkl", "wb"))
    json.dump(rep, open(OUT / "gait_bank_v2.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


# ------------------------------------------------------------------------------------------------------ null walks
def _walk_windows(job):
    from cat_mjlab.cos.default_motion import to_frame
    from cat_mjlab.cos.events import smooth
    from cat_mjlab.pfv2 import motion
    c, lengths, seed = job
    rng = np.random.default_rng(seed)
    q = motion.load_clip(c)
    f = KIN.feats(q)
    v = np.gradient(q[:, :2], 0.02, axis=0); sp = np.linalg.norm(smooth(v, 25), axis=1)
    walk = (sp > 0.3) & (f["top_body"] + motion.clip_floor(KIN, q, f) > 1.22) & (f["hand_z"].max(1) < 0.75)
    out = []
    for L in rng.permutation(lengths)[:6]:
        L = int(L)
        if len(q) < L + 2:
            continue
        for s0 in rng.permutation(np.arange(0, len(q) - L, 25))[:40]:
            w = q[s0:s0 + L]
            if walk[s0:s0 + L].mean() < 0.95:
                continue
            p = w[:, :2]; ch = p[-1] - p[0]; chord = float(np.linalg.norm(ch))
            if chord < 1.0:
                continue
            path = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            if path / chord > 1.05:
                continue
            yaw = math.atan2(ch[1], ch[0])
            qc = to_frame(w, w[0, :2], yaw)
            d, hd = motion.tangent(qc[:, :2])
            if np.degrees(np.ptp(hd)) > 30 or np.abs(qc[:, 1]).max() > 0.15:      # 30 deg = the gait bank's rule
                continue
            fw = KIN.feats(qc)
            dz = motion.PHYS_FLOOR - float(np.percentile(fw["foot_z"].min(1), 5))
            qc[:, 2] += dz
            if any(s0 < o["start"] + o["T"] and o["start"] < s0 + L for o in out):   # non-overlapping
                continue
            out.append(dict(window=f"{c['clip_id']}__nw{s0}", clip=c["clip_id"], take=c["take"], start=int(s0), T=L,
                            chord=chord, path_ratio=path / chord, heading_range_deg=float(np.degrees(np.ptp(hd))),
                            max_lat=float(np.abs(qc[:, 1]).max()), dz=dz, rank=len(out), q=qc.astype(np.float32)))
            break
        if len(out) >= 2:
            break
    return out


def cmd_walks(a):
    import multiprocessing as mp
    from cat_mjlab.pfv2 import motion
    lengths = []
    for src in ("amass_gmr", "ember", "lafan1", "phuma_full"):
        W = set()
        for l in open(NAT / "scenes_v2" / src / "scenes.jsonl"):
            s = json.loads(l)
            if motion.split_of(motion.take_of(s["clip"])) == "train":       # lengths of TRAIN windows only
                W.add(s["window"])
        for w in list(W)[:2000]:
            try:
                lengths.append(np.load(NAT / "scenes_v2" / src / "motions" / f"{w}.npz", mmap_mode="r")["M"].shape[0])
            except Exception:
                pass
    lengths = np.array(lengths)
    print("window length (frames) percentiles", np.percentile(lengths, [0, 10, 50, 90, 100]).tolist(), flush=True)
    clips = [c for c in motion.library_clips("train", min_speed=0.5, min_s=3.0)
             if WALK.search(c["clip_id"]) and not motion.NULL_EXCLUDE.search(c["clip_id"])]
    by_take = {}
    for c in clips:
        by_take.setdefault(c["take"], c)
    jobs = [(c, lengths, motion.seed_of(c["clip_id"])) for c in by_take.values()]
    print(f"{len(jobs)} takes with walk-named TRAIN clips", flush=True)
    out_dir = OUT / "null_walks"; (out_dir / "motions").mkdir(parents=True, exist_ok=True)
    allw = []
    with mp.get_context("fork").Pool(a.jobs, initializer=_init) as pool:
        for res in pool.imap_unordered(_walk_windows, jobs, chunksize=4):
            allw += res
    # one window per take first; a second (non-overlapping) window of a take only to reach a.target windows
    allw.sort(key=lambda r: r["window"])
    first = [r for r in allw if r["rank"] == 0]
    second = [r for r in allw if r["rank"] == 1]
    rng = np.random.default_rng(0)
    sel = first + [second[i] for i in rng.permutation(len(second))[:max(0, a.target - len(first))]]
    with open(out_dir / "windows.jsonl", "w") as fo:
        for r in sel:
            q = r.pop("q")
            np.savez_compressed(out_dir / "motions" / f"{r['window']}.npz", M=q)
            fo.write(json.dumps(r) + "\n")
    print(f"{len(allw)} candidate windows ({len(first)} first-of-take); kept {len(sel)} "
          f"({len(sel) - len(first)} second windows), takes {len({r['take'] for r in sel})}", flush=True)


# ------------------------------------------------------------------------------------------------------ null stats
CTX = None


def _null_init(bank_path):
    global CTX
    import torch
    torch.set_num_threads(1)
    from cat_mjlab.pfv2 import run
    bank = pickle.load(open(bank_path, "rb"))
    CTX = run.Ctx(bank=bank, null=None)


def _null_one(r):
    from cat_mjlab.pfv2 import cf, motion, sig
    from cat_mjlab.pfv2.run import HP
    M = np.load(OUT / "null_walks" / "motions" / f"{r['window']}.npz")["M"].astype(np.float64)
    rng = np.random.default_rng(motion.seed_of(r["window"]))
    fM = CTX.kin.feats(M)
    floor = float(np.median(CTX.kin.stance_sole(M, fM)))
    ds = motion.default_set(CTX.kin, M, CTX.bank, rng, lam_bend=HP["lam_bend"], take=r["take"], fM=fM)
    Q = cf.build(CTX.g, M, ds, neutral_arm=CTX.neutral_arm, floor=floor)
    sig.excursions(CTX.g, CTX.sw, M, Q)
    st = sig.type_stats(CTX.g, M, Q, None)
    return dict(window=r["window"], stats={k: v for k, v in st.items() if not k.startswith("_")},
                arm_x=st["_arm_x"].astype(np.float32))


def seed_of_mod(s):
    import hashlib
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def cmd_null(a):
    import multiprocessing as mp
    from cat_mjlab.pfv2 import sig
    W = [json.loads(l) for l in open(OUT / "null_walks" / "windows.jsonl")]
    # a held-out share of takes (md5 of the take) is kept out of the null for unit check (c) on real walks
    held = [w for w in W if seed_of_mod(w["take"]) % 100 < a.holdout]          # held out by take
    W = [w for w in W if seed_of_mod(w["take"]) % 100 >= a.holdout]
    W = W[:a.limit] if a.limit else W
    print(f"null windows {len(W)}, held out {len(held)}", flush=True)
    t = time.time(); rows = []
    with mp.get_context("fork").Pool(a.jobs, initializer=_null_init, initargs=(str(OUT / "gait_bank_v2.pkl"),)) as pool:
        for k, r in enumerate(pool.imap_unordered(_null_one, W, chunksize=2)):
            rows.append(r)
            if k % 25 == 0:
                print(f"{k}/{len(W)} {time.time() - t:.0f}s", flush=True)
    X = [np.concatenate([r["arm_x"][:, s] for r in rows], 0) for s in (0, 1)]
    mu = np.stack([x.mean(0) for x in X]); icov = np.stack([np.linalg.inv(np.cov(x.T)) for x in X])
    stats = {t_: [r["stats"][t_] for r in rows if t_ in r["stats"]] for t_ in sig.TYPES if t_ not in sig.ARM_TYPES}
    for side, t_ in enumerate(sig.ARM_TYPES):
        stats[t_] = [sig.top_mean(sig.mahalanobis(r["arm_x"][:, side], mu[side], icov[side]), 0.02) for r in rows]
    null = sig.Null(stats, mu, icov, meta=dict(n=len(rows), windows=[r["window"] for r in rows],
                                               held_out=[w["window"] for w in held]))
    json.dump(null.to_dict(), open(OUT / "null.json", "w"))
    print(json.dumps({k: np.percentile(v, [50, 90, 95, 99, 100]).round(3).tolist() for k, v in stats.items()}, indent=1))
    print("tails", null.tail)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("bank", "walks", "null"))
    ap.add_argument("--jobs", type=int, default=11); ap.add_argument("--max-cycles", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--holdout", type=int, default=10)
    ap.add_argument("--target", type=int, default=250)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"bank": cmd_bank, "walks": cmd_walks, "null": cmd_null}[a.cmd](a)
