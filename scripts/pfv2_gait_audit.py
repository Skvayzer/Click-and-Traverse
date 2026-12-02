#!/usr/bin/env python3
"""Step 0 of PF v2 (docs/cos_pf_v2.md): audit of the old COS gait bank and of the COS scenes built on it.

  python scripts/pfv2_gait_audit.py qc     --out ~/nat_data/pfgen/v2/audit
  python scripts/pfv2_gait_audit.py scenes --out ~/nat_data/pfgen/v2/audit --jobs 12 [--control 600]

qc      Neon review Fix 1 QC on every cycle of gait_bank_v1.pkl (read only): vertical closure |z_P - z_0| <= 2 cm
        (the jump D(M) plays at every phase wrap, z[P-1] -> z[0]: the stored cycle drops the closing frame), ptp(z) <= 8 cm,
        stance-foot sole height variation <= 3 cm (ptp over the cycle of the lower foot's lowest proxy point),
        top_body in [1.22, 1.38] m after aligning the median stance-foot sole height to the physical floor (-1 cm).
scenes  every scene of the cluster training corpus (scenes_v2, local copy) and of v3B is mapped to its cycle by gait_src.
        For each window on a failing cycle, D(M) is rebuilt exactly as the old pipeline did (cos_process.one: same rng
        replay -> same cycle and phase0; same foot-floor levelling of cos_clean) and checked against the stored D; then
        the cycle alone is swapped for a QC-clean one (replayed pick_cycle rule on the clean bank, same phase0) and Eq. 3
        (verified_pen: M clear >= 5 cm of all boxes, D penetrates a main box by > 3 cm, synth.verify at 100 Hz) is
        re-evaluated, also for each of the 5 nearest-speed clean cycles. Control: the same swap on a random sample of
        windows whose cycle passed QC (base rate of Eq. 3 flips from any cycle change).
Writes OUT/cycle_qc.json, OUT/scenes_audit.jsonl (one row per affected or control window), OUT/summary.json.
"""
from __future__ import annotations

import argparse
import collections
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
DT = 0.02
PHYS_FLOOR = -0.010
QC = dict(closure=0.02, ptp_z=0.08, stance_var=0.03, top_lo=1.22, top_hi=1.38)
SETS = {"scenes_v2": [NAT / "scenes_v2" / s for s in ("amass_gmr", "ember", "lafan1", "phuma_full")],
        "v3B": [NAT / "natural/v3B/scenes_v3" / s for s in ("amass_gmr", "ember", "lafan1", "new_amass_gmr",
                                                            "new_phuma_full", "phuma_full")]}

G = FF = BANK = CLEAN = None


def _init():
    global G, FF, BANK, CLEAN
    import torch
    torch.set_num_threads(1)
    from cat_mjlab.cos.features import FrameFeatures
    FF = FrameFeatures(); G = FF.g
    BANK = pickle.load(open(NAT / "gait_bank_v1.pkl", "rb"))
    qc = json.load(open(OUT / "cycle_qc.json"))
    CLEAN = [BANK[i] for i, r in enumerate(qc["cycles"]) if r["pass"]]


def cycle_qpos(c):
    P = len(c["z"])
    q = np.zeros((P, 36)); q[:, 2] = c["z"]; q[:, 3:7] = c["rot"]; q[:, 7:] = c["joints"]
    return q


def cycle_qc(c):
    f = FF(cycle_qpos(c))
    stance = f["foot_z"].min(1)
    dz = PHYS_FLOOR - float(np.median(stance))
    top = f["top_body"] + dz
    r = dict(src=list(c["src"]), speed=float(c["speed"]), period=float(c["period"]), stride=float(c["stride"]),
             closure=float(abs(c["z"][-1] - c["z"][0])), ptp_z=float(np.ptp(c["z"])), stance_var=float(np.ptp(stance)),
             top_min=float(top.min()), top_max=float(top.max()), z_mean_levelled=float(np.mean(c["z"]) + dz))
    r["fail"] = [k for k, bad in (("closure", r["closure"] > QC["closure"]), ("ptp_z", r["ptp_z"] > QC["ptp_z"]),
                                  ("stance_var", r["stance_var"] > QC["stance_var"]),
                                  ("top_body", r["top_min"] < QC["top_lo"] or r["top_max"] > QC["top_hi"]))
                 if bad]
    r["pass"] = not r["fail"]
    return r


def cmd_qc(a):
    global FF
    from cat_mjlab.cos.features import FrameFeatures
    FF = FrameFeatures()
    bank = pickle.load(open(NAT / "gait_bank_v1.pkl", "rb"))
    rows = [dict(index=i, **cycle_qc(c)) for i, c in enumerate(bank)]
    out = dict(qc=QC, n=len(rows), n_pass=sum(r["pass"] for r in rows),
               fail_counts=dict(collections.Counter(k for r in rows for k in r["fail"])), cycles=rows)
    json.dump(out, open(OUT / "cycle_qc.json", "w"), indent=1)
    print(f"{out['n_pass']}/{out['n']} cycles pass; fail reasons {out['fail_counts']}")
    for r in sorted(rows, key=lambda r: -r["closure"])[:12]:
        print(f"  #{r['index']:3d} v={r['speed']:.2f} closure={r['closure'] * 100:5.1f} ptp={r['ptp_z'] * 100:5.1f} "
              f"stance={r['stance_var'] * 100:4.1f} top=[{r['top_min']:.2f},{r['top_max']:.2f}] fail={r['fail']}")


def foot_floor(q):
    import torch
    from cat_mjlab.cos.features import _extent
    world, _ = G.primitives(torch.as_tensor(q, dtype=torch.float32))
    lo = _extent(world, G.compiled)[0].numpy()
    return float(np.percentile(lo[:, FF.left_foot + FF.right_foot, 2].min(1), 5))


def build_D(M, cyc, phase0):
    """Old pipeline D: default_motion on the chord-frame M (only its x progress is used), levelled as cos_clean."""
    from cat_mjlab.cos.default_motion import default_motion
    D = default_motion(M, cyc, phase0=phase0)
    D[:, 2] += PHYS_FLOOR - foot_floor(D)
    return D


def window_job(job):
    """job = (set, folder, window, [scene dicts], kind) -> row."""
    from cat_mjlab.cos.default_motion import pick_cycle
    from cat_mjlab.cos.synth import verify
    sname, folder, window, scenes, kind = job
    d = np.load(Path(folder) / "motions" / f"{window}.npz")
    M = d["M"].astype(np.float64); Dst = d["D"].astype(np.float64)
    T = len(M); L = float(np.linalg.norm(M[-1, :2] - M[0, :2]))
    rng = np.random.default_rng([int(hashlib.md5(window.encode()).hexdigest()[:8], 16), 0])
    cyc = pick_cycle(BANK, L / (T * DT), rng)
    phase0 = float(rng.random())
    src = tuple(scenes[0]["gait_src"])
    row = dict(set=sname, folder=Path(folder).name, window=window, kind=kind, src=list(src), T=T,
               replay_cycle_ok=tuple(cyc["src"]) == src, speed_chord=L / (T * DT))
    if not row["replay_cycle_ok"]:
        cyc = next(c for c in BANK if tuple(c["src"]) == src)
    Dre = build_D(M, cyc, phase0)
    row["replay_D_err"] = float(np.abs(Dre - Dst).max())
    # replayed pick on the clean bank (same rng state as the old pick) + same phase0
    rng2 = np.random.default_rng([int(hashlib.md5(window.encode()).hexdigest()[:8], 16), 0])
    cl = pick_cycle(CLEAN if kind == "affected" else [c for c in CLEAN if tuple(c["src"]) != src], L / (T * DT), rng2)
    sp = np.array([c["speed"] for c in CLEAN])
    near = [CLEAN[i] for i in np.argsort(np.abs(sp - L / (T * DT))) if tuple(CLEAN[i]["src"]) != src][:5]
    Dc = build_D(M, cl, phase0)
    Dn = [build_D(M, c, phase0) for c in near]
    sc = []
    for s in scenes:
        boxes = s["boxes"]
        v_old = verify(G, M, Dst, boxes)
        v_cl = verify(G, M, Dc, boxes)
        v_n = [verify(G, M, x, boxes) for x in Dn]
        sc.append(dict(scene=s["scene"], family=s["family"], verified=bool(s.get("verified")),
                       verified_pen=bool(s.get("verified_pen")), old_ok_pen=v_old["ok_pen"], old_d_main=v_old["d_main"],
                       clean_ok_pen=v_cl["ok_pen"], clean_ok=v_cl["ok"], clean_d_main=v_cl["d_main"],
                       near_ok_pen=[v["ok_pen"] for v in v_n], near_d_main=[v["d_main"] for v in v_n]))
    row["clean_src"] = list(cl["src"]); row["scenes"] = sc
    return row


def load_scenes():
    out = []          # (set, folder, window, scenes)
    for sname, folders in SETS.items():
        for f in folders:
            W = collections.defaultdict(list)
            for l in open(f / "scenes.jsonl"):
                s = json.loads(l)
                W[s["window"]].append(s)
            for w, ss in W.items():
                out.append((sname, str(f), w, ss))
    return out


def cmd_scenes(a):
    import multiprocessing as mp
    qc = json.load(open(OUT / "cycle_qc.json"))
    bad = {tuple(r["src"]): r["index"] for r in qc["cycles"] if not r["pass"]}
    idx = {tuple(r["src"]): r["index"] for r in qc["cycles"]}
    allw = load_scenes()
    # census: scenes / windows per cycle, per set
    census = {}
    for sname in SETS:
        rows = [(w, ss) for s_, f, w, ss in allw if s_ == sname]
        sc = [s for _, ss in rows for s in ss]
        on_bad = [s for s in sc if tuple(s["gait_src"]) in bad]
        census[sname] = dict(
            windows=len(rows), scenes=len(sc), scenes_verified=sum(bool(s.get("verified")) for s in sc),
            scenes_verified_pen=sum(bool(s.get("verified_pen")) for s in sc),
            unknown_src=sum(tuple(s["gait_src"]) not in idx for s in sc),
            windows_on_bad=sum(tuple(ss[0]["gait_src"]) in bad for _, ss in rows), scenes_on_bad=len(on_bad),
            scenes_on_bad_verified_pen=sum(bool(s.get("verified_pen")) for s in on_bad),
            per_bad_cycle={f"#{bad[k]}": n for k, n in collections.Counter(tuple(s["gait_src"]) for s in on_bad).items()},
            per_family_on_bad=dict(collections.Counter(s["family"] for s in on_bad)),
            per_family_all=dict(collections.Counter(s["family"] for s in sc)))
        print(sname, json.dumps({k: v for k, v in census[sname].items() if k != "per_family_all"}))
    jobs = [(s_, f, w, ss, "affected") for s_, f, w, ss in allw if tuple(ss[0]["gait_src"]) in bad]
    rng = np.random.default_rng(0)
    good = [x for x in allw if tuple(x[3][0]["gait_src"]) not in bad]
    ctrl = [good[i] for i in rng.choice(len(good), min(a.control, len(good)), replace=False)]
    jobs += [(s_, f, w, ss, "control") for s_, f, w, ss in ctrl]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} window jobs ({sum(j[4] == 'affected' for j in jobs)} affected)", flush=True)
    t = time.time()
    with mp.get_context("fork").Pool(a.jobs, initializer=_init) as pool, open(OUT / "scenes_audit.jsonl", "w") as fo:
        for k, row in enumerate(pool.imap_unordered(window_job, jobs, chunksize=2)):
            fo.write(json.dumps(row) + "\n")
            if k % 200 == 0:
                print(f"{k}/{len(jobs)} {time.time() - t:.0f}s", flush=True)
    summarize(census)


def summarize(census=None):
    rows = [json.loads(l) for l in open(OUT / "scenes_audit.jsonl")]
    if census is None:
        census = json.load(open(OUT / "summary.json"))["census"]
    out = dict(census=census, replay=dict(windows=len(rows), cycle_replayed=sum(r["replay_cycle_ok"] for r in rows),
                                          D_err_p50=float(np.median([r["replay_D_err"] for r in rows])),
                                          D_err_max=float(max(r["replay_D_err"] for r in rows))))
    for sname in SETS:
        for kind in ("affected", "control"):
            sc = [s for r in rows if r["set"] == sname and r["kind"] == kind for s in r["scenes"]]
            base = [s for s in sc if s["verified_pen"]]
            if not sc:
                continue
            fam = collections.defaultdict(lambda: [0, 0])
            for s in base:
                fam[s["family"]][0] += 1; fam[s["family"]][1] += int(not s["clean_ok_pen"])
            out[f"{sname}_{kind}"] = dict(
                scenes=len(sc), verified_pen=len(base),
                old_ok_pen_recomputed=sum(s["old_ok_pen"] for s in base),
                fail_eq3_clean_replay=sum(not s["clean_ok_pen"] for s in base),
                fail_eq3_clean_touch=sum(not s["clean_ok"] for s in base),
                fail_eq3_all5_near=sum(not any(s["near_ok_pen"]) for s in base),
                fail_eq3_any_of5_near=sum(not all(s["near_ok_pen"]) for s in base),
                fail_eq3_frac_of5_mean=float(np.mean([1 - np.mean(s["near_ok_pen"]) for s in base])) if base else None,
                per_family_fail_replay={k: f"{v[1]}/{v[0]}" for k, v in sorted(fam.items())})
    # per QC-failing cycle (step 0: gross vs marginal): its QC record and the Eq.3 outcome of its verified scenes
    qc = json.load(open(OUT / "cycle_qc.json"))
    rec = {tuple(r["src"]): r for r in qc["cycles"]}
    by = collections.defaultdict(lambda: dict(windows=0, verified_pen=0, fail_replay=0, fail_all5=0))
    for r in rows:
        if r["kind"] != "affected":
            continue
        b = by[tuple(r["src"])]; b["windows"] += 1
        for s in r["scenes"]:
            if s["verified_pen"]:
                b["verified_pen"] += 1; b["fail_replay"] += int(not s["clean_ok_pen"]); b["fail_all5"] += int(not any(s["near_ok_pen"]))
    cyc = []
    for src, b in by.items():
        q = rec[src]
        # gross = clearly broken (closure > 5 cm, ptp z > 10 cm, stance variation > 6 cm or top_body outside
        # [1.15, 1.45] m); marginal = fails the Fix-1 QC but within those bounds
        gross = (q["closure"] > 0.05 or q["ptp_z"] > 0.10 or q["stance_var"] > 0.06 or q["top_min"] < 1.15
                 or q["top_max"] > 1.45)
        cyc.append(dict(cycle=f"#{q['index']}", grade="gross" if gross else "marginal",
                        **{k: q[k] for k in ("closure", "ptp_z", "stance_var", "top_min", "top_max") if k in q},
                        fail=q.get("fail"), **b, fail_replay_rate=b["fail_replay"] / max(b["verified_pen"], 1)))
    cyc.sort(key=lambda x: -x["verified_pen"])
    out["by_cycle"] = cyc
    for grade in ("gross", "marginal"):
        g = [c for c in cyc if c["grade"] == grade]
        out[f"by_grade_{grade}"] = dict(cycles=len(g), windows=sum(c["windows"] for c in g),
                                        verified_pen=sum(c["verified_pen"] for c in g),
                                        fail_replay=sum(c["fail_replay"] for c in g), fail_all5=sum(c["fail_all5"] for c in g))
    json.dump(out, open(OUT / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("census", "by_cycle")}, indent=1))
    print(json.dumps(cyc[:12], indent=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("qc", "scenes", "summary"))
    ap.add_argument("--out", default=str(NAT / "pfgen/v2/audit"))
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--control", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    {"qc": cmd_qc, "scenes": cmd_scenes, "summary": lambda a: summarize()}[a.cmd](a)
