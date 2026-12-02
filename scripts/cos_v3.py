#!/usr/bin/env python3
"""COS scenes v3: clean, levelled, rebalanced COS data for the natural-motion planner (docs/cos_natural_motion.md, S2).

Builds on scenes v2 (C0-cleaned v1.1). Steps (each a sub-command, run in order; all CPU):

  mine    Floor levelling BEFORE event mining. Every clip of the v2 libraries (dropped sources skipped) is levelled to the
          C0 floor (p5 of the per-frame lowest foot point -> -1.0 cm) and the G0 detectors + clean tier run on the levelled
          features. Writes OUT/events_lv.jsonl (per clip: dz, events with the original clean flag) and new event windows
          for high_step / crawl events that no kept v2 scene covers (OUT/windows_new.jsonl, levelled qpos in OUT/wq/).
  synth   COS synthesis (scripts/cos_process.py `one`, unchanged rules) of the new windows -> OUT/<source>/scenes.jsonl;
          then run scripts/cos_clean.py on OUT/manifest.json (C0, same rules as v2).
  audit   Gates per v2 scene and per new scene (reasons are not exclusive, all are recorded):
            phuma_subset   PHUMA subset not whitelisted (game_motion, humman, fitness, music, kungfu, perform, haa500, aist,
                           dance, animation); idea400 ("<gesture> while walking") only for families without an arms part
            name_ml        multilingual clip-name filter (EXCLUDE_ML: English + German game-motion + gesture tokens)
            event_gone     an event of the scene is no longer a clean event of the same family after levelling
            not_pen        not verified_pen (the paper's delta = 3 cm: D(M) penetrates the main part by > 3 cm; v2 kept `ok`)
            selfpen        M self-penetrates (35-primitive proxy, non-adjacent pairs, calibrated rule) by > 1.5 cm beyond the
                           neutral-walking p99.9 for >= 3 frames
            skate          M's height-weighted planted-foot skating > 0.12 m/s
            arm_unexplained  a hand above 0.72 m while its proxy clearance to every box is > 0.35 m for >= 0.3 s
  walks   Clean open-space walks (family `open`): 5 s windows (<= 4 per clip, non-overlapping) of walking clips with no event, straight, 0.3-1.3 m/s, that
          pass selfpen / skate / arm gates; room walls + 0-2 distractors >= 0.5 m from the motion.
  build   OUT/scenes_v3/<source>/scenes.jsonl (+ motions as symlinks), manifest.json, take_split_v3.json (cos_splits hash),
          summary.json with the S2 gate numbers.

  python scripts/cos_v3.py mine  --manifest /l/.../cos/scenes_v2/manifest.json --out /l/.../cos/natural/v3 --jobs 24
  python scripts/cos_v3.py synth --out /l/.../cos/natural/v3 --gait-bank /l/.../cos/gait_bank_v1.pkl --jobs 24
  python scripts/cos_clean.py --manifest /l/.../natural/v3/new/manifest.json --out /l/.../natural/v3/new_c0 --jobs 24
  python scripts/cos_v3.py audit --manifest .../scenes_v2/manifest.json --new .../v3/new_c0/manifest.json --out .../v3 --jobs 24
  python scripts/cos_v3.py walks --manifest .../scenes_v2/manifest.json --out .../v3 --gait-bank ... --jobs 24
  python scripts/cos_v3.py build --out .../v3
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
DT = 0.02
PHYS_FLOOR = -0.010
FAMS = ("duck", "crawl", "high_step", "sideways", "arms_in", "arms_tucked", "arms_raised", "detour", "multi", "open")
ARMS = ("arms_in", "arms_tucked", "arms_raised")
PHUMA_KEEP = {"humanml", "EgoBody", "GRAB", "idea400", "custom"}
PHUMA_LOWER_ONLY = {"idea400"}                    # "<gesture> while walking": no arms families, gates on everything else
EXCLUDE_ML = re.compile(
    r"fight|combo|kick|punch|boxing|martial|danc|karate|weapon|sword|katana|shield|projectile|spear|dual_?wield|wield|"
    r"slash|strike|attack|angriff|waffe|schlag|schie|schwert|zauber|magie|tanz|durchdring|verschling|nachbild|hieb|stich|"
    r"(?<![a-z])cast|spell|emote|gesture|geste|lick|(?<![a-z])eat(?![a-z])|eating|drink|clap|salute|cheer|taunt|zombie|"
    r"wave|waving|comb|hair|nose|(?<![a-z])face|phone|bottle|throw|stumble|push|yoga|stretch|exercise|fitness|music|"
    r"kungfu|perform|haa500|aist|golf|tennis|basket|soccer|ball|(?<![a-z])sit|lie_|lying|pick|squat|kneel_down_with|jump|"
    r"(?<![a-z])hop(?![a-z])|flip|cartwheel|acrobat|raise_?(?:your|both|the|one)?_?(?:left_|right_)?hands?|hands?_?up|"
    r"celebrat|applau|hug|shake|pointing|number_\d|rowing|swim|climb|conduct|play_|playing|guitar|violin|drum|mop|sweep|"
    r"brush|wash|bag|take_it|getting_up|get_?up|stand_?up|money", re.I)
GATE = dict(selfpen_excess=0.015, selfpen_frames=3, skate=0.12, arm_hand_z=0.72, arm_clear=0.35, arm_frames=15)
SELFCOL_CALIB = os.environ.get("COS_SELFCOL_CALIB", "/l/users/konstantin.smirnov/cos/e5_eval/audit/selfcol_walk_calibration.json")
G = FF = SC = A = None


def take_of(clip):
    return re.sub(r"(__r\d+)$", "", clip)


def split_of(take):
    h = int(hashlib.sha1(take.encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else ("val" if h < 15 else "train")


def _init(a=None):
    global G, FF, SC, A
    import torch
    torch.set_num_threads(1)
    from cat_mjlab.cos.features import FrameFeatures
    from cat_mjlab.cos.selfcol import SelfCollision
    from cat_mjlab.exact_geometry import ExactGeometry
    G = ExactGeometry(); FF = FrameFeatures(G); SC = SelfCollision(G, calib=SELFCOL_CALIB); A = a


def libraries(man):
    out = []
    for lib in man["libraries"]:
        for l in open(Path(lib) / "clips.jsonl"):
            c = json.loads(l); c["lib"] = lib
            out.append(c)
    return out


def name_text(c):
    return (c["clip_id"] + " " + c.get("member", "")).replace("stageii", "").replace("_poses", "")


def source_reason(source, subset, families, text):
    """Reasons from the clip's provenance (no motion needed)."""
    r = []
    if source == "phuma":
        if subset not in PHUMA_KEEP:
            r.append("phuma_subset")
        elif subset in PHUMA_LOWER_ONLY and any(f in ARMS for f in families):
            r.append("phuma_subset")
    if EXCLUDE_ML.search(text):
        r.append("name_ml")
    return r


# ------------------------------------------------------------------------------------------------------------------ mine
def _mine_one(c):
    from cat_mjlab.cos.events import clean, detect
    q = np.asarray(np.load(Path(c["lib"]) / f"qpos_{c['shard']:03d}.npy", mmap_mode="r")[c["start"]:c["start"] + c["frames"]],
                   np.float64)
    if len(q) < 30:
        return c["clip_id"], None, []
    F = FF(q)
    floor = float(np.percentile(F["foot_z"].min(1), 5))
    dz = PHYS_FLOOR - floor
    for k in ("top", "top_body", "hand_z", "knee_z", "foot_z"):
        F[k] = F[k] + dz
    F["pelvis"] = F["pelvis"].copy(); F["pelvis"][:, 2] += dz
    F["hand_xyz"] = F["hand_xyz"].copy(); F["hand_xyz"][..., 2] += dz
    ev = detect(F)
    out = []
    for fam, lst in ev.items():
        for a0, b0, mag in lst:
            ok = bool(clean(fam, a0, b0, F, c["clip_id"] + " " + c.get("member", ""), c["source"]))
            out.append([fam, int(a0), int(b0), round(float(mag), 3), ok])
    return c["clip_id"], round(dz, 4), out


def cmd_mine(a):
    man = json.load(open(a.manifest)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    clips = [c for c in libraries(man) if c["source"] not in man.get("dropped_sources", [])]
    # kept v2 scenes: (clip, family) -> clip-frame intervals, through the v1 library windows (clip_frame0)
    wins = {}
    for lib in man["libraries"]:
        for l in open(Path(lib) / "windows.jsonl"):
            w = json.loads(l); wins[w["id"]] = w
    covered = collections.defaultdict(list)
    for folder in man["scene_folders"]:
        for l in open(Path(folder) / "scenes.jsonl"):
            s = json.loads(l)
            if not s.get("verified"):
                continue
            f0 = wins[s["window"]]["clip_frame0"]
            for fam, (e0, e1) in zip(s["families"], s["event_frames"]):
                covered[(s["clip"], fam)].append((f0 + e0, f0 + e1))
    import multiprocessing as mp
    t = time.time(); n = 0
    wq = out / "wq"; wq.mkdir(exist_ok=True)
    by_id = {c["clip_id"]: c for c in clips}
    new = []
    with mp.get_context("fork").Pool(a.jobs, initializer=_init) as pool, open(out / "events_lv.jsonl", "w") as fe:
        for cid, dz, evs in pool.imap_unordered(_mine_one, clips, chunksize=16):
            n += 1
            fe.write(json.dumps(dict(clip=cid, dz=dz, events=evs)) + "\n")
            if n % 5000 == 0:
                print(f"{n}/{len(clips)} clips {time.time() - t:.0f}s", flush=True)
            if dz is None:
                continue
            c = by_id[cid]
            if source_reason(c["source"], c["subset"], ["high_step"], name_text(c)):
                continue
            kept = []
            for fam, e0, e1, mag, ok in evs:
                if not ok or fam not in ("high_step", "crawl"):
                    continue
                if any(e0 < b and a_ < e1 for a_, b in covered.get((cid, fam), [])):
                    continue
                kept.append(dict(family=fam, f0=e0, f1=e1, mag=mag))
            if kept:
                new.append((c, dz, kept))
    # windows: clean new events +- 1.5 s, merged, 3-12 s (cos_process.cmd_events rule); levelled qpos per window
    nw = 0
    with open(out / "windows_new.jsonl", "w") as fw:
        for c, dz, kept in new:
            kept.sort(key=lambda x: x["f0"]); groups = []; T = c["frames"]
            for x in kept:
                a0, b0 = max(0, x["f0"] - 75), min(T, x["f1"] + 75)
                if groups and a0 <= groups[-1]["b"] and b0 - groups[-1]["a"] <= 600:
                    g = groups[-1]; g["b"] = max(g["b"], b0); g["events"].append([x["family"], x["f0"], x["f1"], x["mag"]])
                else:
                    groups.append(dict(a=a0, b=b0, events=[[x["family"], x["f0"], x["f1"], x["mag"]]]))
            q = None
            for k, g in enumerate(groups):
                if g["b"] - g["a"] < 150:
                    need = 150 - (g["b"] - g["a"]); g["a"] = max(0, g["a"] - need // 2); g["b"] = min(T, g["b"] + need - need // 2)
                g["b"] = min(g["b"], g["a"] + 600)
                if q is None:
                    q = np.asarray(np.load(Path(c["lib"]) / f"qpos_{c['shard']:03d}.npy", mmap_mode="r")[c["start"]:c["start"] + T],
                                   np.float32).copy()
                    q[:, 2] += dz
                wid = f"{c['clip_id']}__lv{k}"
                np.save(wq / f"{wid}.npy", q[g["a"]:g["b"]])
                fw.write(json.dumps(dict(id=wid, clip=c["clip_id"], source=c["source"], subset=c["subset"], take=take_of(c["clip_id"]),
                                         licence=c["licence"], qpos_file=str(wq / f"{wid}.npy"), a=0, b=g["b"] - g["a"],
                                         clip_frame0=g["a"], dz=dz, lib=c["lib"],
                                         events=[[f, e0 - g["a"], e1 - g["a"], m] for f, e0, e1, m in g["events"]],
                                         families=sorted({e[0] for e in g["events"]}))) + "\n")
                nw += 1
    print(f"MINE DONE clips {n}, new windows {nw} {time.time() - t:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------- synth
def cmd_synth(a):
    import cos_process
    out = Path(a.out) / "new"
    W = [json.loads(l) for l in open(Path(a.out) / "windows_new.jsonl")]
    by_src = collections.defaultdict(list)
    for w in W:
        by_src[Path(w["lib"]).name].append(w)
    import multiprocessing as mp
    folders = []
    for src, ws in by_src.items():
        d = out / src; (d / "motions").mkdir(parents=True, exist_ok=True); folders.append(str(d))
        pa = argparse.Namespace(gait_bank=a.gait_bank, feasibility=None, tracked_dir=None, k=6, tries=150, composites=3,
                                seed=0, out=str(d), jobs=a.jobs, limit=None)
        t = time.time(); ns = 0
        with mp.get_context("fork").Pool(a.jobs, initializer=cos_process.init, initargs=(pa,)) as pool, \
                open(d / "scenes.jsonl", "w") as fs, open(d / "attempts.jsonl", "w") as fa:
            for info, scenes, attempts in pool.imap_unordered(cos_process.one, ws, chunksize=1):
                for s in scenes:
                    fs.write(json.dumps(s, default=cos_process._j) + "\n"); ns += 1
                for x in attempts:
                    fa.write(json.dumps(x, default=cos_process._j) + "\n")
        print(f"SYNTH {src}: {len(ws)} windows -> {ns} scenes {time.time() - t:.0f}s", flush=True)
    json.dump(dict(schema="cos-scenes-v3-new", scene_folders=folders, libraries=[], dropped_sources=[]),
              open(out / "manifest.json", "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------------- audit
def motion_gates(M):
    """Window-level gates on a levelled M [T, 36]: self-penetration (calibrated) and height-weighted planted skating."""
    import torch
    d, w, e, we = SC.depth(M)
    over = e > GATE["selfpen_excess"]          # e = depth - (calibrated tol - TOL) = depth beyond the neutral-walk p99.9
    # longest run of frames over the threshold
    run = best = 0
    for v in over:
        run = run + 1 if v else 0; best = max(best, run)
    world, _ = G.primitives(torch.as_tensor(M, dtype=torch.float32))
    names = G.shape_names
    ix = [names.index(f"{sd}_sole") for sd in ("left", "right")]
    cen = world["centers"][:, ix].numpy(); hz = G.compiled["half_sizes"][ix].numpy()[None, :, 2]
    low = cen[..., 2] - hz - PHYS_FLOOR
    # retargeted mocap feet are often pitched, so the flat-sole bottom of a planted foot sits 2-5 cm above the levelled
    # floor and the contact weight 2 - 2^(h/3 cm) would vanish (skate read 0); heights are taken relative to the clip's own
    # stance level (p5 of the lower sole), subtracted only when it is above the floor
    low = low - max(0.0, float(np.percentile(low.min(1), 5)))
    v = np.linalg.norm(np.diff(cen[..., :2], axis=0), axis=-1) / DT
    hm = np.maximum(low[1:], low[:-1]); wgt = np.clip(2 - np.power(2.0, np.clip(hm, 0, None) / 0.03), 0, 1)
    skate = float((wgt * v).sum() / max(1e-6, wgt.sum())) if wgt.sum() > 0 else 0.0
    return dict(selfpen_excess_max=round(float(max(0.0, e.max())), 4), selfpen_run=int(best),
                selfpen_pair=SC.pair_name(we[int(e.argmax())]) if e.max() > 0.01 else None, skate=round(skate, 4))


def arm_gate(M, boxes, F=None):
    from cat_mjlab.cos.synth import boxes_arrays
    F = F if F is not None else FF(M)
    hz = F["hand_z"]                                                  # [T, 2] lowest point of the hand spheres
    if boxes:
        v, _ = G.separation(np.asarray(M, np.float32), boxes_arrays(boxes))
        hc = v.float().numpy()[:, G.hand_shapes.cpu().numpy()]       # [T, 2]
    else:
        hc = np.full_like(hz, 10.0)
    bad = (hz > GATE["arm_hand_z"]) & (hc > GATE["arm_clear"])
    best = 0
    for s in range(2):
        run = 0
        for x in bad[:, s]:
            run = run + 1 if x else 0; best = max(best, run)
    return int(best)


def _audit_window(job):
    folder, window, scenes, lv = job
    d = np.load(Path(folder) / "motions" / f"{window}.npz")
    M = d["M"].astype(np.float64)
    mg = motion_gates(M)
    F = FF(M)
    res = []
    for s in scenes:
        r = []
        r += source_reason(s["source"], s["subset"], s["families"], s["_text"])
        if lv is not None:
            f0, evs = lv
            for fam, (e0, e1) in zip(s["families"], s["event_frames"]):
                if not any(f == fam and ok and (f0 + e0) < b and a_ < (f0 + e1) for f, a_, b, _, ok in evs):
                    r.append("event_gone"); break
        if not s.get("verified_pen"):
            r.append("not_pen")
        if mg["selfpen_run"] >= GATE["selfpen_frames"]:
            r.append("selfpen")
        if mg["skate"] > GATE["skate"]:
            r.append("skate")
        ag = arm_gate(M, s["boxes"], F)
        if ag >= GATE["arm_frames"]:
            r.append("arm_unexplained")
        res.append(dict(scene=s["scene"], window=window, folder=folder, family=s["family"], families=s["families"],
                        source=s["source"], subset=s["subset"], take=take_of(s["clip"]), reasons=r, arm_run=ag, **mg))
    return res


def cmd_audit(a):
    man = json.load(open(a.manifest)); out = Path(a.out)
    texts = {c["clip_id"]: name_text(c) for c in libraries(man)}
    lv = {}
    for l in open(out / "events_lv.jsonl"):
        x = json.loads(l); lv[x["clip"]] = x["events"]
    wins = {}
    for lib in man["libraries"]:
        for l in open(Path(lib) / "windows.jsonl"):
            w = json.loads(l); wins[w["id"]] = w["clip_frame0"]
    jobs = []
    sets = [("v2", man["scene_folders"])]
    if a.new and Path(a.new).exists():
        sets.append(("new", json.load(open(a.new))["scene_folders"]))
    for tag, folders in sets:
        for folder in folders:
            byw = collections.OrderedDict()
            for l in open(Path(folder) / "scenes.jsonl"):
                s = json.loads(l)
                if not s.get("verified"):
                    continue
                s["_text"] = texts.get(s["clip"], s["clip"]); s["_set"] = tag
                byw.setdefault(s["window"], []).append(s)
            for w, ss in byw.items():
                # v2 scenes: event persistence after levelling; new scenes were mined on levelled clips already
                f0 = wins.get(w) if tag == "v2" else None
                lvj = (f0, lv.get(ss[0]["clip"], [])) if f0 is not None else None
                jobs.append((folder, w, ss, lvj))
    print(f"audit: {len(jobs)} windows, {sum(len(j[2]) for j in jobs)} scenes", flush=True)
    import multiprocessing as mp
    t = time.time(); n = 0
    with mp.get_context("fork").Pool(a.jobs, initializer=_init) as pool, open(out / "audit.jsonl", "w") as fo:
        for res in pool.imap_unordered(_audit_window, jobs, chunksize=4):
            for r in res:
                fo.write(json.dumps(r) + "\n")
            n += 1
            if n % 500 == 0:
                print(f"{n}/{len(jobs)} windows {time.time() - t:.0f}s", flush=True)
    print(f"AUDIT DONE {time.time() - t:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------- walks
WALK_NAME = re.compile(r"walk|stroll|wander|locomot", re.I)


def _walk_one(job):
    from cat_mjlab.cos.default_motion import to_frame
    from cat_mjlab.cos.synth import Body
    c, dz, evs, seed = job
    rng = np.random.default_rng(seed)
    q = np.asarray(np.load(Path(c["lib"]) / f"qpos_{c['shard']:03d}.npy", mmap_mode="r")[c["start"]:c["start"] + c["frames"]], np.float64)
    q[:, 2] += dz
    T = len(q); W = 250; out = []                     # 5 s windows (2 s chunk + history + start offsets), 1 s stride
    busy = np.zeros(T, bool)
    for fam, e0, e1, mag, ok in evs:
        busy[max(0, e0 - 50):e1 + 50] = True
    starts = list(range(0, max(0, T - W), 50)); rng.shuffle(starts)
    for s0 in starts:
        if len(out) >= 4:
            break
        if busy[s0:s0 + W].any():
            continue
        qw = q[s0:s0 + W]
        p = qw[:, :2]; ch = p[-1] - p[0]; L = float(np.linalg.norm(ch))
        path = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        sp = path / (W * DT)
        if L < 1.0 or path / L > 1.3 or not (0.3 <= sp <= 1.3):
            continue
        yaw = math.atan2(ch[1], ch[0])
        qc = to_frame(qw, qw[0, :2], yaw)
        mg = motion_gates(qc)
        if mg["selfpen_run"] >= GATE["selfpen_frames"] or mg["skate"] > GATE["skate"]:
            continue
        if arm_gate(qc, []) >= GATE["arm_frames"]:
            continue
        Mb = Body(G, qc)
        xr = (float(min(qc[:, 0].min(), 0.)) - 1.0, float(qc[:, 0].max()) + 1.0)
        yl = float(Mb.hi[..., 1].max()) + 0.05 + rng.uniform(0.5, 1.5); yr = float(Mb.lo[..., 1].min()) - 0.05 - rng.uniform(0.5, 1.5)
        Lx = xr[1] - xr[0]; xc = (xr[0] + xr[1]) / 2; Hh = rng.uniform(1.8, 2.6)
        boxes = [dict(center=[xc, yl + 0.1, Hh / 2], half=[Lx / 2, 0.1, Hh / 2], yaw=0., role="wall", kind="room_wall"),
                 dict(center=[xc, yr - 0.1, Hh / 2], half=[Lx / 2, 0.1, Hh / 2], yaw=0., role="wall", kind="room_wall")]
        for _ in range(int(rng.integers(0, 3))):
            for _try in range(30):
                h = [rng.uniform(0.1, 0.4), rng.uniform(0.1, 0.4), rng.uniform(0.2, 0.6)]
                b = dict(center=[rng.uniform(*xr), rng.uniform(yr + h[1], yl - h[1]), h[2]], half=h, yaw=float(rng.uniform(-math.pi, math.pi)),
                         role="distractor", kind="box")
                if float(Mb.sep([b])[0].min()) >= 0.5:
                    boxes.append(b); break
        busy[s0:s0 + W] = True                          # windows of one clip never overlap
        wid = f"{c['clip_id']}__ow{s0}"
        out.append(dict(scene=f"{wid}__open", window=wid, clip=c["clip_id"], source=c["source"], subset=c["subset"],
                        licence=c["licence"], family="open", families=["open"], kinds=["open"], n_obstacles=0,
                        event_frames=[[0, W]], chord=dict(origin=qw[0, :2].tolist(), yaw=yaw, length=L), verified=True,
                        verified_pen=True, tracked=None, tracked_clear=None, n_distractors=len(boxes) - 2, boxes=boxes,
                        dz=dz, speed=round(sp, 3), **mg, _M=qc.astype(np.float32)))
    return out


def cmd_walks(a):
    man = json.load(open(a.manifest)); out = Path(a.out) / "walks"; (out / "motions").mkdir(parents=True, exist_ok=True)
    lv = {}
    for l in open(Path(a.out) / "events_lv.jsonl"):
        x = json.loads(l); lv[x["clip"]] = (x["dz"], x["events"])
    jobs = []
    for c in libraries(man):
        if c["source"] in man.get("dropped_sources", []) or c["clip_id"] not in lv or lv[c["clip_id"]][0] is None:
            continue
        txt = name_text(c)
        named_walk = bool(WALK_NAME.search(txt))
        if c["source"] == "phuma" and c["subset"] not in ("humanml", "custom"):
            continue
        if not named_walk and c["source"] != "phuma":
            continue
        if source_reason(c["source"], c["subset"], ["open"], txt) or c["frames"] < 320:
            continue
        jobs.append((c, lv[c["clip_id"]][0], lv[c["clip_id"]][1], int(hashlib.md5(c["clip_id"].encode()).hexdigest()[:8], 16)))
    rng = np.random.default_rng(0); rng.shuffle(jobs)
    jobs = jobs[: a.max_clips]
    print(f"walks: {len(jobs)} candidate clips", flush=True)
    import multiprocessing as mp
    n = 0; t = time.time()
    with mp.get_context("fork").Pool(a.jobs, initializer=_init) as pool, open(out / "scenes.jsonl", "w") as fs:
        for res in pool.imap_unordered(_walk_one, jobs, chunksize=4):
            for s in res:
                M = s.pop("_M")
                np.savez_compressed(out / "motions" / f"{s['window']}.npz", M=M, D=M)
                fs.write(json.dumps(s) + "\n"); n += 1
    print(f"WALKS DONE {n} scenes {time.time() - t:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------- build
def cmd_build(a):
    out = Path(a.out); dst = out / "scenes_v3"; dst.mkdir(parents=True, exist_ok=True)
    audit = {}
    for l in open(out / "audit.jsonl"):
        r = json.loads(l); audit[r["scene"]] = r
    folders = {}
    n_in, kept = collections.Counter(), collections.Counter()
    reasons = collections.defaultdict(collections.Counter); first = collections.Counter()
    takes = {}
    srcs = [("v2", Path(a.v2_manifest))]
    if (out / "new_c0" / "manifest.json").exists():
        srcs.append(("new", out / "new_c0" / "manifest.json"))
    stats = collections.defaultdict(list)
    handles = {}

    def writer(name):
        if name not in handles:
            (dst / name / "motions").mkdir(parents=True, exist_ok=True)
            handles[name] = open(dst / name / "scenes.jsonl", "w"); folders[name] = str(dst / name)
        return handles[name]

    for tag, mp_ in srcs:
        for folder in json.load(open(mp_))["scene_folders"]:
            name = ("new_" if tag == "new" else "") + Path(folder).name
            for l in open(Path(folder) / "scenes.jsonl"):
                s = json.loads(l)
                if not s.get("verified"):
                    continue
                n_in[s["family"]] += 1
                r = audit.get(s["scene"])
                if r is None:
                    reasons["not_audited"][s["family"]] += 1; continue
                for x in r["reasons"]:
                    reasons[x][s["family"]] += 1
                stats["skate"].append(r["skate"]); stats["selfpen"].append(r["selfpen_excess_max"])
                if r["reasons"]:
                    first[r["reasons"][0]] += 1; continue
                w = writer(name)
                link = dst / name / "motions" / f"{s['window']}.npz"
                if not link.is_symlink():
                    link.symlink_to(Path(folder) / "motions" / f"{s['window']}.npz")
                s["v3_set"] = tag
                w.write(json.dumps(s) + "\n")
                kept[s["family"]] += 1; takes[take_of(s["clip"])] = split_of(take_of(s["clip"]))
                stats["kept_skate"].append(r["skate"]); stats["kept_selfpen"].append(r["selfpen_excess_max"])
    wk = out / "walks"
    if (wk / "scenes.jsonl").exists():
        for l in open(wk / "scenes.jsonl"):
            s = json.loads(l)
            w = writer("walks")
            link = dst / "walks" / "motions" / f"{s['window']}.npz"
            if not link.is_symlink():
                link.symlink_to(wk / "motions" / f"{s['window']}.npz")
            s["v3_set"] = "walks"; w.write(json.dumps(s) + "\n")
            kept["open"] += 1; takes[take_of(s["clip"])] = split_of(take_of(s["clip"]))
            stats["kept_skate"].append(s["skate"]); stats["kept_selfpen"].append(s["selfpen_excess_max"])
    for h in handles.values():
        h.close()
    json.dump(takes, open(dst / "take_split_v3.json", "w"))
    # split x family counts and the balanced test-set capacity (unique windows per family in test takes)
    split_fam = collections.defaultdict(collections.Counter); test_windows = collections.defaultdict(set)
    for name, f in folders.items():
        for l in open(Path(f) / "scenes.jsonl"):
            s = json.loads(l); sp = takes[take_of(s["clip"])]; split_fam[sp][s["family"]] += 1
            if sp == "test":
                test_windows[s["family"]].add(s["window"])
    tot = sum(kept.values()); arms = sum(kept[f] for f in ARMS)
    sk = np.array(stats["kept_skate"]); spn = np.array(stats["kept_selfpen"])
    summary = dict(
        gates=GATE, phuma_keep=sorted(PHUMA_KEEP), phuma_lower_only=sorted(PHUMA_LOWER_ONLY),
        scenes_in=dict(n_in), kept=dict(kept), kept_total=tot,
        removed_by_reason={k: dict(v) for k, v in reasons.items()}, removed_first_reason=dict(first),
        arms_share_scenes=round(arms / max(1, tot), 4),
        game_motion_kept=sum(1 for f in folders.values() for l in open(Path(f) / "scenes.jsonl") if '"game_motion"' in l),
        kept_selfpen_over_1p5cm_share=round(float((spn > 0.015).mean()), 4) if len(spn) else None,
        kept_skate_median=round(float(np.median(sk)), 4) if len(sk) else None,
        all_skate_median_before=round(float(np.median(stats["skate"])), 4) if stats["skate"] else None,
        all_selfpen_over_1p5cm_share_before=round(float((np.array(stats["selfpen"]) > 0.015).mean()), 4) if stats["selfpen"] else None,
        split_family={k: dict(v) for k, v in split_fam.items()},
        test_unique_windows_per_family={k: len(v) for k, v in test_windows.items()})
    json.dump(summary, open(dst / "summary.json", "w"), indent=1)
    json.dump(dict(schema="cos-scenes-v3", scene_folders=list(folders.values()), libraries=[], dropped_sources=[],
                   take_split=str(dst / "take_split_v3.json"), summary=summary, log="docs/cos_natural_motion.md"),
              open(dst / "manifest.json", "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("mine", "synth", "audit", "walks", "build"))
    ap.add_argument("--manifest"); ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--gait-bank"); ap.add_argument("--new"); ap.add_argument("--max-clips", type=int, default=1500)
    ap.add_argument("--v2-manifest", default="/l/users/konstantin.smirnov/cos/scenes_v2/manifest.json")
    ap.add_argument("--gate", default="", help="override gate thresholds, e.g. 'skate=0.30,selfpen_excess=0.03,arm_frames=50' "
                                               "(S2 option B, docs/cos_natural_motion.md)")
    a = ap.parse_args()
    for kv in filter(None, a.gate.split(",")):
        k, v = kv.split("="); assert k in GATE, k
        GATE[k] = type(GATE[k])(float(v)) if isinstance(GATE[k], int) else float(v)
    if a.gate:
        print(json.dumps(dict(gate=GATE)), flush=True)
    dict(mine=cmd_mine, synth=cmd_synth, audit=cmd_audit, walks=cmd_walks, build=cmd_build)[a.cmd](a)


if __name__ == "__main__":
    main()
