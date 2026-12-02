#!/usr/bin/env python3
"""E1 (RSS 2027, H1): counterfactual-necessity ablation scenes on exactly the C0-kept COS windows.

  python scripts/e1_synth.py --arm nocf|anticf|ws --cos-manifest /l/.../cos/scenes_v2/manifest.json --out OUT --jobs 12

For every C0-kept, verified COS scene (scenes v2) one counterpart scene is built on the same levelled window M (same
scene name, family label, event frames, chord, tracked flag), written in the same order, so per-window and per-family
counts match COS and planner chunks can be paired by scene name:

  nocf    the same event samplers (cat_mjlab/cos/kinds.KINDS) and fit search (K = 6 fits, 150 tries per event,
          near-duplicate rejection) with acceptance Eq. 1 (M clears every candidate box by >= m) and Eq. 2 (main part
          within m + slack of M) only. Eq. 3 (D(M) penetrates the main part by > 3 cm) is dropped, including its
          proposal-side form: the duck samplers cap the beam / shelf / ceiling bottom at D's top - 2 cm, and here they
          see a D without a top (no other sampler reads D). Fits are assigned to the event's COS scenes kind-matched
          first; multi scenes compose one random fit per event; distractors and room walls as COS (synth.distractors,
          synth.room_walls).
  anticf  as nocf with Eq. 3 negated: D(M) clears the main part (separation >= 0). Conditional secondary arm.
  cos_ref, cos_d0, cos_d7, cos_m3, cos_m8  (E9) Eq. 1-3 with threshold delta / margin m of VARIANTS; the duck samplers'
          D cap follows delta (bottom <= top of D - (delta - 1 cm)); cos_ref = delta 3 cm, m 5 cm (the COS rule).
  cos_real (E7) the COS rule + the realism bounds of scripts/cos_process.realism inside acceptance (beam 0.8-1.6 m,
          crawl ceiling/table 0.35-0.95 m, hurdle 0.08-0.6 m, gap 0.30-1.2 m, counter 0.6-1.0 m).
  ws      SWAP-style W\\S (arXiv 2610.25711 hindsight placement): no events, no D. Every non-wall box of the COS scene
          (main, support, distractor) becomes a grounded box with the same half-extents and a uniform random yaw,
          placed uniformly in the room (x in the COS distractor range [min(0, min x_M) - 1, max x_M + 1], centre y
          between the COS scene's room walls) such that M clears it by >= m at 100 Hz; the room walls are kept.

Every scene is verified at 100 Hz (synth.verify: M clearance >= m against all boxes). Diagnostics: D's separation to
the main parts (nocf / anticf) or to all placed boxes (ws), whether Eq. 3 holds by chance, M's clearance to the
non-wall boxes (tightness). tracked_clear (SONIC-tracked rollout vs the new boxes) is recomputed: the planner data
build uses the tracked rollout only when it clears by >= 3 cm. Output: OUT/<source>/scenes.jsonl, OUT/<source>/motions
(symlink to the COS levelled motions), OUT/manifest.json, OUT/summary.json.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARM_SEED = dict(nocf=101, anticf=102, ws=103, cos_ref=104, cos_d0=105, cos_d7=106, cos_m3=107, cos_m8=108, cos_real=109)
# E9 synthesis variants (same counterpart pipeline): Eq. 3 threshold delta and clearance margin m (Eq. 1; Eq. 2 band
# m + slack). cos_ref = the default (delta 3 cm, m 5 cm) through this pipeline, the reference for the sweeps.
VARIANTS = dict(cos_ref=dict(delta=0.03, margin=0.05), cos_d0=dict(delta=0.0, margin=0.05),
                cos_d7=dict(delta=0.07, margin=0.05), cos_m3=dict(delta=0.03, margin=0.03),
                cos_m8=dict(delta=0.03, margin=0.08),
                cos_real=dict(delta=0.03, margin=0.05, realism=True))   # E7: + realism bounds inside acceptance
A = G = FF = None


def _j(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def init(a):
    global A, G, FF
    import torch
    torch.set_num_threads(1)
    from cat_mjlab.cos.features import FrameFeatures
    A = a
    FF = FrameFeatures(); G = FF.g
    if a.arm in VARIANTS:                 # clearance margin m: module constants of synth and kinds (read at call time)
        import cat_mjlab.cos.kinds as kinds_mod
        import cat_mjlab.cos.synth as synth_mod
        synth_mod.MARGIN = kinds_mod.MARGIN = VARIANTS[a.arm]["margin"]


class ShiftTopD:
    """D seen by the proposal samplers of a COS variant with Eq. 3 threshold delta: the duck samplers' cap 'bottom <=
    top of D - 2 cm' becomes 'bottom <= top of D - (delta - 1 cm)' (= the COS cap for delta = 3 cm)."""

    def __init__(self, D, delta):
        self.lo, self.pel = D.lo, D.pel
        self.hi = D.hi.copy(); self.hi[..., 2] += 0.03 - delta


class NoTopD:
    """D as seen by the proposal samplers in nocf / anticf: its top is +inf, which removes the duck samplers' cap
    'obstacle bottom <= top of D - 2 cm' (the proposal-side form of Eq. 3). No other sampler reads D."""

    def __init__(self, D):
        self.lo, self.pel = D.lo, D.pel
        self.hi = D.hi.copy(); self.hi[..., 2] = np.inf


def fits_e1(ev, M, D, st, rng, mode, *, K=6, tries=150):
    """kinds.fits_for_event with acceptance Eq. 1 + Eq. 2 (nocf), Eq. 1 + Eq. 2 + not-Eq.-3' (anticf: D clears), or
    Eq. 1-3 with the variant's margin and delta (VARIANTS)."""
    from cat_mjlab.cos.kinds import KINDS, descriptor, near_duplicate
    from cat_mjlab.cos.synth import MARGIN, SLACK, check
    frames = np.arange(0, len(M.pel), 2)
    samplers = KINDS[ev["family"]]
    delta = VARIANTS[mode]["delta"] if mode in VARIANTS else None
    real = VARIANTS.get(mode, {}).get("realism", False)
    if real:
        sys.path.insert(0, str(ROOT / "scripts"))
        from cos_process import realism
    Dp = ShiftTopD(D, delta) if delta is not None else NoTopD(D)
    acc, kept, n = [], [], 0
    for i in range(tries):
        cand = samplers[i % len(samplers)](ev, M, Dp, st, rng)
        n += 1
        if cand is None:
            continue
        cm, cmain, dmin, region = check(M, D, cand, frames)
        if not (cm >= MARGIN and cmain <= MARGIN + SLACK):
            continue
        if mode == "anticf" and dmin < 0:
            continue
        if delta is not None and not dmin < -delta:
            continue
        desc = descriptor(cand)
        if real and not realism(desc[0], cand):
            continue
        if near_duplicate(desc, kept):
            continue
        kept.append(desc)
        acc.append(dict(boxes=cand, m_clear=cm, m_clear_main=cmain, d_pen=-dmin, kind=desc[0]))
        if len(acc) >= K:
            break
    return acc, n


def compose(parts, M, D, Mq, Dq, xr, rng):
    from cat_mjlab.cos.synth import distractors, room_walls, verify
    main = [b for p in parts for b in p["boxes"]]
    dis = distractors(M, D, main, rng, x_range=xr)
    walls = room_walls(M, D, rng, xr)
    boxes = main + dis + walls
    ver = verify(G, Mq, Dq, boxes)
    return boxes, dis, ver


def cf_scenes(scenes, Mq, Dq, M, D, rng, mode):
    """Counterparts of one window's COS scenes for nocf / anticf."""
    from cat_mjlab.cos.synth import MARGIN, MIN_PEN
    st = FF(Mq)
    xr = (float(min(Mq[:, 0].min(), 0.)) - 1.0, float(Mq[:, 0].max()) + 1.0)
    keys = sorted({(f, int(a), int(b)) for s in scenes for f, (a, b) in zip(s["families"], s["event_frames"])})
    fits, tried = {}, 0
    for k in keys:
        fits[k], n = fits_e1(dict(family=k[0], fa=k[1], fb=k[2]), M, D, st, rng, mode, K=A.k, tries=A.tries)
        tried += n
    used = collections.defaultdict(set)
    out = []
    for s in scenes:
        parts_keys = [(f, int(a), int(b)) for f, (a, b) in zip(s["families"], s["event_frames"])]
        rec = None
        if len(parts_keys) == 1:
            k = parts_keys[0]; want = s["kinds"][0]; F = fits[k]
            order = sorted(range(len(F)), key=lambda i: (i in used[k], F[i]["kind"] != want, i))
            for i in order[:3]:
                boxes, dis, ver = compose([F[i]], M, D, Mq, Dq, xr, rng)
                if ver["m_clear"] >= MARGIN:
                    rec = (boxes, dis, ver, [F[i]], dict(reused=i in used[k], kind_matched=F[i]["kind"] == want))
                    used[k].add(i)
                    break
        else:
            for _ in range(3):
                parts = [fits[k][int(rng.integers(len(fits[k])))] for k in parts_keys if fits[k]]
                if not parts:
                    break
                boxes, dis, ver = compose(parts, M, D, Mq, Dq, xr, rng)
                if ver["m_clear"] >= MARGIN:
                    rec = (boxes, dis, ver, parts, dict(reused=False, kind_matched=None, parts=len(parts),
                                                        parts_wanted=len(parts_keys)))
                    break
        if rec is None:
            out.append((s, None))
            continue
        boxes, dis, ver, parts, extra = rec
        mains = [b for b in boxes if b["role"] == "main"]
        nonwall = [b for b in boxes if b["role"] != "wall"]
        q = dict(m_clear=ver["m_clear"], d_main=ver["d_main"], d_pen=-ver["d_main"], d_pen_body=-ver["d_main_body"],
                 slack_main=min(p["m_clear_main"] for p in parts),
                 m_clear_nonwall=float(M.sep(nonwall)[0].min()) if nonwall else None)
        e1 = dict(arm=mode, cf=bool(ver["d_main"] < -MIN_PEN), d_touch=bool(ver["d_main"] < 0), **extra)
        if mode in VARIANTS:
            e1["eq3_variant"] = bool(ver["d_main"] < -VARIANTS[mode]["delta"])
        out.append((s, dict(boxes=boxes, kinds=[p["kind"] for p in parts], n_distractors=len(dis), quality=q,
                            verified=bool(ver["m_clear"] >= MARGIN), e1=e1)))
    return out, tried


def ws_scenes(scenes, Mq, Dq, M, rng):
    """SWAP-style W\\S counterparts: grounded boxes of the COS scene's sizes, uniformly placed where M is clear."""
    from cat_mjlab.cos.synth import Body, MARGIN, upsample
    Mu = Body(G, upsample(Mq))
    Dfull = Body(G, Dq)
    xr = (float(min(Mq[:, 0].min(), 0.)) - 1.0, float(Mq[:, 0].max()) + 1.0)
    out = []
    for s in scenes:
        walls = [b for b in s["boxes"] if b["role"] == "wall"]
        src = [b for b in s["boxes"] if b["role"] != "wall"]
        if len(walls) >= 2:
            up = max(walls, key=lambda b: b["center"][1]); dn = min(walls, key=lambda b: b["center"][1])
            y_hi = up["center"][1] - up["half"][1]; y_lo = dn["center"][1] + dn["half"][1]
        else:
            y_lo, y_hi = -2.0, 2.0
        placed, failed, tries_used = [], 0, 0
        for b in src:
            h = [float(x) for x in b["half"]]
            ok = None
            for t in range(A.ws_tries):
                c = [rng.uniform(*xr), rng.uniform(y_lo, y_hi), h[2]]
                nb = dict(center=c, half=h, yaw=float(rng.uniform(-math.pi, math.pi)), role="ws",
                          kind=b.get("kind", "?"), src_role=b["role"])
                tries_used += 1
                if Mu.sep([nb])[0].min() >= MARGIN:
                    ok = nb
                    break
            if ok is None:
                failed += 1
            else:
                placed.append(ok)
        boxes = placed + [dict(w) for w in walls]
        m_clear = float(Mu.sep(boxes)[0].min())               # = synth.verify's M check (50 Hz + midpoints, all boxes)
        q = dict(m_clear=m_clear,
                 m_clear_nonwall=float(M.sep(placed)[0].min()) if placed else None,
                 d_all=float(Dfull.sep(placed)[0].min()) if placed else None)
        e1 = dict(arm="ws", boxes_wanted=len(src), boxes_placed=len(placed), place_tries=tries_used,
                  d_hits_any=bool(placed and q["d_all"] < 0), cf_any=bool(placed and q["d_all"] < -0.03))
        out.append((s, dict(boxes=boxes, kinds=s["kinds"], n_distractors=0, quality=q,
                            verified=bool(m_clear >= MARGIN), e1=e1)))
    return out


def one(job):
    from cat_mjlab.cos.synth import Body
    folder, window, scenes = job
    t0 = time.time()
    d = np.load(Path(folder) / "motions" / f"{window}.npz")
    Mq = d["M"].astype(np.float64); Dq = d["D"].astype(np.float64)
    tr = d["tracked"].astype(np.float64) if "tracked" in d.files else None
    rng = np.random.default_rng([int(hashlib.md5(window.encode()).hexdigest()[:8], 16), ARM_SEED[A.arm]])
    M, D = Body(G, Mq), Body(G, Dq)
    tried = 0
    if A.arm == "ws":
        res = ws_scenes(scenes, Mq, Dq, M, rng)
    else:
        res, tried = cf_scenes(scenes, Mq, Dq, M, D, rng, A.arm)
    TR = Body(G, tr) if tr is not None else None
    recs = []
    for s, new in res:
        if new is None:
            recs.append(dict(scene=s["scene"], family=s["family"], missing=True))
            continue
        r = {k: v for k, v in s.items() if k not in ("boxes", "kinds", "quality", "reverify", "tracked_clear_v1",
                                                       "tracked_clear", "verified", "verified_pen", "n_distractors")}
        r.update(new)
        r["tracked_clear"] = float(TR.sep(new["boxes"])[0].min()) if TR is not None else None
        r["verified_pen"] = bool(r["verified"] and new["e1"].get("cf", False))
        r["e1"]["cos_d_pen"] = s["quality"]["d_pen"]; r["e1"]["cos_m_clear"] = s["quality"]["m_clear"]
        r["e1"]["cos_tracked_clear"] = s.get("tracked_clear")
        recs.append(r)
    return folder, window, recs, tried, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARM_SEED))
    ap.add_argument("--cos-manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=6); ap.add_argument("--tries", type=int, default=150)
    ap.add_argument("--ws-tries", type=int, default=200)
    a = ap.parse_args()
    man = json.load(open(a.cos_manifest)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs, order = [], {}
    for folder in man["scene_folders"]:
        byw = collections.OrderedDict()
        for l in open(Path(folder) / "scenes.jsonl"):
            s = json.loads(l)
            if not s.get("verified"):
                continue
            order[s["scene"]] = len(order)
            byw.setdefault(s["window"], []).append(s)
        jobs += [(folder, w, ss) for w, ss in byw.items()]
        (out / Path(folder).name).mkdir(exist_ok=True)
        link = out / Path(folder).name / "motions"
        if not link.exists():
            link.symlink_to(Path(folder) / "motions")
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"arm {a.arm}: {len(jobs)} windows, {sum(len(j[2]) for j in jobs)} COS scenes", flush=True)
    import multiprocessing as mp
    got = collections.defaultdict(list); t = time.time(); secs = []; tried = 0
    with mp.get_context("fork").Pool(a.jobs, initializer=init, initargs=(a,)) as pool:
        for k, (folder, window, recs, n, dt) in enumerate(pool.imap_unordered(one, jobs, chunksize=2)):
            got[folder] += recs; secs.append(dt); tried += n
            if k % 250 == 0:
                print(f"{k}/{len(jobs)} windows {time.time() - t:.0f}s", flush=True)
    S = collections.defaultdict(collections.Counter); stats = collections.defaultdict(lambda: collections.defaultdict(list))
    folders = []
    for folder in man["scene_folders"]:
        name = Path(folder).name; folders.append(str(out / name))
        recs = sorted(got.get(folder, []), key=lambda r: order[r["scene"]])
        with open(out / name / "scenes.jsonl", "w") as fo:
            for r in recs:
                fam = r["family"]; S[fam]["cos"] += 1
                if r.get("missing"):
                    S[fam]["missing"] += 1
                    continue
                fo.write(json.dumps(r, default=_j) + "\n")
                S[fam]["written"] += 1; S[fam]["verified"] += int(r["verified"])
                e = r["e1"]; q = r["quality"]
                for key in ("cf", "d_touch", "reused", "kind_matched", "d_hits_any", "cf_any", "eq3_variant"):
                    if e.get(key) is not None:
                        S[fam][key] += int(bool(e[key]))
                if "boxes_wanted" in e:
                    S[fam]["boxes_wanted"] += e["boxes_wanted"]; S[fam]["boxes_placed"] += e["boxes_placed"]
                S[fam]["tracked_clear3"] += int(r.get("tracked_clear") is not None and r["tracked_clear"] >= 0.03)
                S[fam]["cos_tracked_clear3"] += int(e.get("cos_tracked_clear") is not None and e["cos_tracked_clear"] >= 0.03)
                for key in ("m_clear_nonwall", "d_pen", "d_all"):
                    if q.get(key) is not None:
                        stats[fam][key].append(q[key])
                stats[fam]["cos_d_pen"].append(e["cos_d_pen"])
    pct = lambda v: [round(float(x), 4) for x in np.percentile(v, [10, 50, 90])] if v else None
    fam_summary = {f: dict(counts=dict(S[f]), **{f"{k}_p10_50_90": pct(v) for k, v in stats[f].items()}) for f in sorted(S)}
    tot = collections.Counter()
    for f in S:
        tot.update(S[f])
    summ = dict(arm=a.arm, cos_manifest=a.cos_manifest, windows=len(jobs), total=dict(tot), by_family=fam_summary,
                params=dict(k=a.k, tries=a.tries, ws_tries=a.ws_tries, seed=ARM_SEED[a.arm]), fit_tries=tried,
                seconds=round(time.time() - t), window_seconds_p50_p99=[round(float(np.percentile(secs, 50)), 2),
                                                                        round(float(np.percentile(secs, 99)), 2)])
    json.dump(summ, open(out / "summary.json", "w"), indent=1, default=_j)
    m2 = dict(man); m2.update(schema="cos-scenes-v2-e1", version=f"E1 arm {a.arm} on scenes v2 windows",
                              scene_folders=folders, e1_arm=a.arm, e1_summary="summary.json", log="docs E1 LOG.md")
    m2.pop("clean", None)
    json.dump(m2, open(out / "manifest.json", "w"), indent=1)
    print("DONE", json.dumps(dict(tot)), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
