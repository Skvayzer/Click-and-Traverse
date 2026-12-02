#!/usr/bin/env python3
"""Window sets for the PF-inverse vs COS comparison (docs/cos_pf_inverse.md).

  python scripts/pf_sets.py --out ~/nat_data/pfgen --jobs 12

Sets (no test take ever; take split = sha1 rule of scripts/cos_splits.py; takes of test-200 checked explicitly):
  tune     ~60 TRAIN windows (old-COS windows of all families, straight walks, no-event windows, gestures); the only data
           used to tune PF hyper-parameters
  compare  val windows first, topped up with train windows from takes disjoint from the tuning takes:
             cos      ~155 windows with cleaned old COS scenes (v3B), quotas per family (>= 40 arms_raised, all
                      high_step / crawl)
             noevent  ~100 5 s windows of clean clips where the old pipeline placed nothing (no clean event within the
                      window +- 1 s) but M deviates from D (p90 over frames of the max primitive displacement from D*
                      >= DEV_MIN m, a generator-independent measure)
             walk     ~50 v3B straight walks (negative control)
             gesture  ~30 5 s windows of walking clips named as gestures (waving, phone, drinking, ...; old pipeline
                      excludes them by name), negative control for REJECT
Each window's levelled chord-frame M is written to OUT/motions/<id>.npz; records to OUT/sets/{tune,compare}.jsonl.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.setdefault("COS_SELFCOL_CALIB", str(Path.home() / "nat_data/e5_eval/audit/selfcol_walk_calibration.json"))
NAT = Path.home() / "nat_data"
V3B = NAT / "natural/v3B/scenes_v3"
DT = 0.02
DEV_MIN = 0.20
GESTURE = re.compile(r"wave|waving|gesture|salute|clap|cheer|taunt|phone|drink|hands?_?up|raise_?(?:your|both|the|one)?_?"
                     r"(?:left_|right_)?hands?|pointing|applau|conduct|scratch|comb|hair", re.I)
FAMS = ("duck", "crawl", "high_step", "sideways", "arms_in", "arms_tucked", "arms_raised", "detour", "multi")
QUOTA_CMP = dict(arms_raised=40, high_step=99, crawl=99, duck=16, detour=16, sideways=12, arms_in=12, arms_tucked=12,
                 multi=8)
QUOTA_TUNE = dict(arms_raised=6, high_step=4, crawl=1, duck=4, detour=4, sideways=4, arms_in=4, arms_tucked=4, multi=3)


def take_of(clip):
    return re.sub(r"(__r\d+)$", "", clip)


def split_of(take):
    h = int(hashlib.sha1(take.encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else ("val" if h < 15 else "train")


def seed_of(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def cos_windows():
    """window -> dict(family, scenes [(folder, scene)], take, split, npz)."""
    W = {}
    for f in sorted(V3B.glob("*/scenes.jsonl")):
        if f.parent.name == "walks":
            continue
        for l in open(f):
            s = json.loads(l)
            w = W.setdefault(s["window"], dict(window=s["window"], clip=s["clip"], take=take_of(s["clip"]),
                                               source=s["source"], subset=s.get("subset"), fams=collections.Counter(),
                                               scenes=[], npz=str(f.parent / "motions" / f"{s['window']}.npz")))
            w["fams"][s["family"]] += 1; w["scenes"].append(s["scene"])
    for w in W.values():
        w["family"] = w["fams"].most_common(1)[0][0]; w["fams"] = dict(w["fams"])
        w["split"] = split_of(w["take"])
    return W


def walk_windows():
    out = []
    for l in open(V3B / "walks/scenes.jsonl"):
        s = json.loads(l)
        out.append(dict(window=s["window"], clip=s["clip"], take=take_of(s["clip"]), source=s["source"],
                        subset=s.get("subset"), family="open", split=split_of(take_of(s["clip"])),
                        npz=str(V3B / "walks/motions" / f"{s['window']}.npz")))
    return out


G = BANK = FF = None


def _init():
    global G, BANK
    import torch
    torch.set_num_threads(1)
    import cos_v3
    cos_v3._init()
    from cat_mjlab.exact_geometry import ExactGeometry
    G = cos_v3.G
    BANK = pickle.load(open(NAT / "gait_bank_v1.pkl", "rb"))


def dev_score(qc, wid):
    """p90 over frames of the max primitive displacement between M and D* (phase-matched D)."""
    import torch
    from cat_mjlab.cos.pf_inverse import default_set
    Ds, k, _ = default_set(qc, BANK, np.random.default_rng(seed_of(wid)))   # as built: D not levelled (documented)
    a, _ = G.primitives(torch.as_tensor(qc, dtype=torch.float32))
    b, _ = G.primitives(torch.as_tensor(Ds[k], dtype=torch.float32))
    d = (a["centers"] - b["centers"]).norm(dim=-1).amax(1).numpy()
    return float(np.percentile(d, 90))


def _cut(job):
    """5 s windows of one clip outside clean events (no-event) or anywhere (gesture); gates as v3B."""
    import cos_v3
    from cat_mjlab.cos.default_motion import to_frame
    c, dz, evs, kind, seed = job
    rng = np.random.default_rng(seed)
    q = np.asarray(np.load(Path(c["lib"]) / f"qpos_{c['shard']:03d}.npy", mmap_mode="r")[c["start"]:c["start"] + c["frames"]],
                   np.float64)
    q[:, 2] += dz
    T = len(q); W = 250; out = []
    busy = np.zeros(T, bool)
    if kind == "noevent":
        for fam, e0, e1, mag, ok in evs:
            if ok:
                busy[max(0, e0 - 50):e1 + 50] = True
    starts = list(range(0, max(0, T - W), 50)); rng.shuffle(starts)
    for s0 in starts:
        if len(out) >= 1:
            break
        if busy[s0:s0 + W].any():
            continue
        qw = q[s0:s0 + W]
        p = qw[:, :2]; ch = p[-1] - p[0]; L = float(np.linalg.norm(ch))
        path = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()); sp = path / (W * DT)
        if L < (1.0 if kind == "noevent" else 0.6) or not (0.3 <= sp <= 1.6):
            continue
        qc = to_frame(qw, qw[0, :2], math.atan2(ch[1], ch[0]))
        mg = cos_v3.motion_gates(qc)
        if mg["selfpen_run"] >= 3 or mg["skate"] > 0.30:
            continue
        wid = f"{c['clip_id']}__pf{s0}"
        ds = dev_score(qc, wid)
        if kind == "noevent" and ds < DEV_MIN:
            continue
        out.append(dict(window=wid, clip=c["clip_id"], take=take_of(c["clip_id"]), source=c["source"], subset=c["subset"],
                        family=kind, split=split_of(take_of(c["clip_id"])), dz=dz, s0=s0, dev_score=round(ds, 3),
                        chord=round(L, 3), speed=round(sp, 3), skate=mg["skate"], _M=qc.astype(np.float32)))
    return out


def libraries():
    man = json.load(open(NAT / "scenes_v2/manifest_local.json"))
    out = []
    for lib in man["libraries"]:
        for l in open(Path(lib) / "clips.jsonl"):
            c = json.loads(l); c["lib"] = lib
            if c["source"] in man.get("dropped_sources", []):
                continue
            out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(NAT / "pfgen")); ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--n-noevent", type=int, default=100); ap.add_argument("--n-gesture", type=int, default=30)
    ap.add_argument("--n-walk", type=int, default=50)
    a = ap.parse_args()
    out = Path(a.out); (out / "motions").mkdir(parents=True, exist_ok=True); (out / "sets").mkdir(exist_ok=True)
    import cos_v3
    test200 = {json.loads(l)["take"] for l in open(NAT / "splits_v2/test200.jsonl")}
    ok_take = lambda t: split_of(t) != "test" and t not in test200
    rng = np.random.default_rng(0)
    CW = cos_windows()
    # ---------------- tuning set: train takes only
    tune, tune_takes = [], set()
    by_fam = collections.defaultdict(list)
    for w in CW.values():
        if w["split"] == "train" and ok_take(w["take"]):
            by_fam[w["family"]].append(w)
    for f in by_fam:
        by_fam[f].sort(key=lambda w: seed_of(w["window"]))
    for f, k in QUOTA_TUNE.items():
        got = 0
        for w in by_fam[f]:
            if got >= k:
                break
            if w["take"] in tune_takes:
                continue
            tune.append(dict(w, group="cos")); tune_takes.add(w["take"]); got += 1
    walks = walk_windows()
    tw = [w for w in walks if w["split"] == "train" and ok_take(w["take"])]
    tw.sort(key=lambda w: seed_of(w["window"]))
    for w in tw:
        if sum(1 for x in tune if x["group"] == "walk") >= 16:
            break
        if w["take"] not in tune_takes:
            tune.append(dict(w, group="walk")); tune_takes.add(w["take"])
    # ---------------- comparison: cos windows (val first, then train from non-tuning takes)
    cmp_, cmp_takes = [], set()
    for f, k in QUOTA_CMP.items():
        pool = [w for w in CW.values() if w["family"] == f and ok_take(w["take"]) and w["take"] not in tune_takes]
        pool.sort(key=lambda w: (w["split"] != "val", seed_of(w["window"])))
        per_take = collections.Counter(); got = 0
        for w in pool:
            if got >= k:
                break
            if per_take[w["take"]] >= 2:
                continue
            cmp_.append(dict(w, group="cos")); per_take[w["take"]] += 1; cmp_takes.add(w["take"]); got += 1
    cw = [w for w in walks if ok_take(w["take"]) and w["take"] not in tune_takes]
    cw.sort(key=lambda w: (w["split"] != "val", seed_of(w["window"])))
    for w in cw[: a.n_walk]:
        cmp_.append(dict(w, group="walk")); cmp_takes.add(w["take"])
    # ---------------- no-event and gesture windows from the libraries (levelled with the v3 dz)
    lv = {}
    for l in open(NAT / "natural/v3B/events_lv.jsonl"):
        x = json.loads(l); lv[x["clip"]] = (x["dz"], x["events"])
    used_clips = {w["clip"] for w in CW.values()} | {w["clip"] for w in walks}
    jobs = collections.defaultdict(list)
    for c in libraries():
        if c["clip_id"] not in lv or lv[c["clip_id"]][0] is None or c["frames"] < 300:
            continue
        t = take_of(c["clip_id"])
        if not ok_take(t) or c["clip_id"] in used_clips:
            continue
        txt = cos_v3.name_text(c)
        sp = split_of(t)
        if GESTURE.search(txt) and not (c["source"] == "phuma" and c["subset"] not in cos_v3.PHUMA_KEEP):
            jobs["gesture"].append((c, lv[c["clip_id"]][0], lv[c["clip_id"]][1], "gesture", seed_of(c["clip_id"])))
        elif not cos_v3.source_reason(c["source"], c["subset"], ["open"], txt):
            jobs["noevent"].append((c, lv[c["clip_id"]][0], lv[c["clip_id"]][1], "noevent", seed_of(c["clip_id"])))
    import multiprocessing as mp
    need = dict(noevent=(a.n_noevent, 8), gesture=(a.n_gesture, 4))
    with mp.get_context("fork").Pool(a.jobs, initializer=_init) as pool:
        for kind, js in jobs.items():
            js.sort(key=lambda j: (split_of(take_of(j[0]["clip_id"])) != "val", j[4]))
            n_cmp, n_tune = need[kind]
            got_c = got_t = 0; per_take = collections.Counter()
            print(f"{kind}: {len(js)} candidate clips", flush=True)
            for res in pool.imap(_cut, js, chunksize=4):
                for w in res:
                    t = w["take"]
                    if per_take[t] >= 1:
                        continue
                    M = w.pop("_M")
                    if w["split"] == "train" and got_t < n_tune and t not in cmp_takes and (got_c >= n_cmp or seed_of(t) % 3 == 0):
                        np.savez_compressed(out / "motions" / f"{w['window']}.npz", M=M)
                        w["npz"] = str(out / "motions" / f"{w['window']}.npz")
                        tune.append(dict(w, group=kind)); tune_takes.add(t); got_t += 1; per_take[t] += 1
                    elif got_c < n_cmp and t not in tune_takes:
                        np.savez_compressed(out / "motions" / f"{w['window']}.npz", M=M)
                        w["npz"] = str(out / "motions" / f"{w['window']}.npz")
                        cmp_.append(dict(w, group=kind)); cmp_takes.add(t); got_c += 1; per_take[t] += 1
                if got_c >= n_cmp and got_t >= n_tune:
                    break
            print(f"{kind}: compare {got_c}, tune {got_t}", flush=True)
    assert not (tune_takes & cmp_takes), "tuning and comparison takes overlap"
    assert all(split_of(w["take"]) != "test" and w["take"] not in test200 for w in tune + cmp_)
    for name, S in (("tune", tune), ("compare", cmp_)):
        with open(out / "sets" / f"{name}.jsonl", "w") as fo:
            for w in S:
                fo.write(json.dumps(w) + "\n")
    summ = {k: {f"{g}/{f}/{s}": n for (g, f, s), n in v.items()} for k, v in
            {name: collections.Counter((w["group"], w["family"], w["split"]) for w in S) for name, S in
             (("tune", tune), ("compare", cmp_))}.items()}
    summ["n"] = dict(tune=len(tune), compare=len(cmp_)); summ["dev_min"] = DEV_MIN
    json.dump(summ, open(out / "sets" / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
