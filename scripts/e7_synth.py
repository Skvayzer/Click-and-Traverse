#!/usr/bin/env python3
"""E7: COS scenes for the windows that scenes v1.1 skipped (chord < 0.5 m), in an event-direction frame, with the realism
bounds inside acceptance, C0-cleaned and floor-levelled like scenes v2.

  python scripts/e7_synth.py --bundle B (scripts/e7_extract.py output) --gait-bank gait_bank_v1.pkl \
      --take-split take_split.json --out OUT --jobs 12

Frame (replaces the chord frame and its chord >= 0.5 m filter): origin = the start pelvis; +x = the direction of the pelvis
displacement over the union of the window's events +- 0.5 s ('event'); if that is < 0.10 m, the whole window's
displacement ('window'); if that is < 0.10 m too, the circular-mean pelvis heading over the events ('heading').
D(M) = cat_mjlab/cos/default_motion in that frame (upright walk along +x, distance-indexed on M's progress; cycle speed =
progress / duration). C0 (scripts/cos_clean.py, amendments 1-2): window flags on M; a flagged window yields no scenes
(removed.jsonl); kept windows are levelled (M by dz = -1 cm - floor_M, D by its own floor). Synthesis on the levelled M/D:
fits_e1(mode cos_real) = COS acceptance (Eq. 1-3, m 5 cm, slack 20 cm, delta 3 cm) + cos_process.realism inside
acceptance, K = 6 fits / 150 tries per event, multi composites (<= 3), distractors, room walls, 100 Hz verification
(synth.verify), sideways -> arms_in relabel when D's trunk/head/shoulders do not hit. The SONIC rollout is re-anchored to
the reference root path and heading (cos_process rule, physical height) and its clearance recomputed.
"""
import argparse, collections, hashlib, json, math, pickle, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
DT = 0.02
A = BANK = TAKES = None


def init(a):
    global A, BANK, TAKES
    import torch
    torch.set_num_threads(1)
    import cos_clean
    cos_clean.init(a.out)
    A = a; BANK = pickle.load(open(a.gait_bank, "rb")); TAKES = json.load(open(a.take_split))


def frame_of(qw, events):
    from cat_mjlab.cos.default_motion import yaw_of_q
    T = len(qw)
    a0 = max(0, min(e[1] for e in events) - 25); b0 = min(T - 1, max(e[2] for e in events) + 25)
    for kind, (i, j) in (("event", (a0, b0)), ("window", (0, T - 1))):
        d = qw[j, :2] - qw[i, :2]
        if np.linalg.norm(d) >= 0.10:
            return math.atan2(d[1], d[0]), kind
    y = yaw_of_q(qw[a0:b0 + 1, 3:7])
    return float(math.atan2(np.sin(y).mean(), np.cos(y).mean())), "heading"


def one(job):
    import cos_clean
    from cat_mjlab.cos.default_motion import default_motion, pick_cycle, qmul, qyaw, station, to_frame, yaw_of_q
    from cat_mjlab.cos.synth import Body, distractors, room_walls, verify
    from cos_process import realism
    from cos_splits import split_of, take_of
    from e1_synth import fits_e1
    src, w = job
    G, FF = cos_clean.G, cos_clean.FF
    z = np.load(Path(A.bundle) / src / "win" / f"{w['id']}.npz")
    qw = z["qw"].astype(np.float64); tr = z["tracked"].astype(np.float64) if "tracked" in z.files else None
    T = len(qw)
    rng = np.random.default_rng([int(hashlib.md5(w["id"].encode()).hexdigest()[:8], 16), A.seed])
    evs = [(f, max(0, int(e0)), min(T, int(e1))) for f, e0, e1, _ in w["events"]]
    evs = [e for e in evs if e[2] - e[1] >= 2]
    take = take_of(w["clip"]); split = TAKES.get(take, split_of(take))
    info = dict(window=w["id"], source=w["source"], T=T, split=split, families=w["families"])
    if not evs:
        info["skip"] = "no_event"; return info, [], None
    yaw, fkind = frame_of(qw, evs)
    qc = to_frame(qw, qw[0, :2], yaw)
    f = cos_clean.window_flags(qc, w["clip"])
    reasons = [r for r in cos_clean.ORDER if f[r]]
    f.pop("trick_frames", None)
    info.update(frame=fkind, yaw=yaw, reasons=reasons)
    if reasons:
        return info, [], None
    dz = cos_clean.PHYS_FLOOR - f["floor"]; qc[:, 2] += dz
    s = station(qc); prog = float(s[-1] - s[0])
    cyc = pick_cycle(BANK, max(prog, 0.) / (T * DT), rng)
    Dq = default_motion(qc, cyc, phase0=float(rng.random()))
    dzD = cos_clean.PHYS_FLOOR - cos_clean.foot_floor(Dq); Dq[:, 2] += dzD
    M, D = Body(G, qc), Body(G, Dq); st = FF(qc)
    tr_c = None
    if tr is not None:
        tr_c = to_frame(tr, qw[0, :2], yaw); n = min(len(tr_c), T); tr_c = tr_c[:n].copy()
        tr_c[:, :2] = qc[:n, :2]
        tr_c[:, 3:7] = qmul(qyaw(yaw_of_q(qc[:n, 3:7]) - yaw_of_q(tr_c[:, 3:7])), tr_c[:, 3:7])
    per_event = []
    for e_i, (fam, fa, fb) in enumerate(evs):
        acc, _ = fits_e1(dict(family=fam, fa=fa, fb=fb), M, D, st, rng, "cos_real", K=A.k, tries=A.tries)
        per_event.append((e_i, fam, fa, fb, acc))
    plans = [([(e_i, fam, fa, fb, o)], f"e{e_i}k{k}") for e_i, fam, fa, fb, acc in per_event for k, o in enumerate(acc)]
    ev_with = [x for x in per_event if x[4]]
    if len(ev_with) >= 2:
        for c in range(3):
            plans.append(([(e_i, fam, fa, fb, acc[int(rng.integers(len(acc)))]) for e_i, fam, fa, fb, acc in ev_with], f"multi{c}"))
    xr = (float(min(qc[:, 0].min(), 0.)) - 1.0, float(qc[:, 0].max()) + 1.0)
    TR = Body(G, tr_c) if tr_c is not None else None
    scenes = []
    for parts, tag in plans:
        main = [b for p in parts for b in p[4]["boxes"]]
        dis = distractors(M, D, main, rng, x_range=xr); walls = room_walls(M, D, rng, xr)
        boxes = main + dis + walls
        ver = verify(G, qc, Dq, boxes)
        fam0 = parts[0][1]
        label = "arms_in" if fam0 == "sideways" and ver["d_main_body"] >= 0 and len(parts) == 1 else fam0
        kinds = [p[4]["kind"] for p in parts]
        scenes.append(dict(scene=f"{w['id']}__{tag}", window=w["id"], clip=w["clip"], source=w["source"], subset=w["subset"],
                           licence=w.get("licence"), family=label if len(parts) == 1 else "multi",
                           families=[p[1] for p in parts], kinds=kinds, n_obstacles=len(parts),
                           event_frames=[[p[2], p[3]] for p in parts],
                           chord=dict(origin=qw[0, :2].tolist(), yaw=yaw, length=float(np.linalg.norm(qw[-1, :2] - qw[0, :2])),
                                      frame=fkind, progress=prog),
                           gait_src=cyc["src"], split=split,
                           quality=dict(m_clear=ver["m_clear"], d_pen=-ver["d_main"], d_pen_body=-ver["d_main_body"],
                                        slack_main=min(p[4]["m_clear_main"] for p in parts),
                                        realistic=all(realism(k, p[4]["boxes"]) for k, p in zip(kinds, parts))),
                           verified=ver["ok"], verified_pen=ver["ok_pen"], tracked=w.get("tracked_flag"),
                           tracked_clear=float(TR.sep(boxes)[0].min()) if TR is not None else None,
                           n_distractors=len(dis), boxes=boxes, dz=dz, clean_v2=True, e7=True))
    mot = None
    if scenes:
        mot = dict(M=qc.astype(np.float32), D=Dq.astype(np.float32), dz=dz, dz_D=dzD,
                   **({"tracked": tr_c.astype(np.float32)} if tr_c is not None else {}))
    info.update(progress=prog, scenes=len(scenes), events=len(evs), fitted=sum(1 for x in per_event if x[4]))
    return info, scenes, mot


def run(job):
    info, scenes, mot = one(job)
    if mot is not None:
        np.savez_compressed(Path(A.out) / job[0] / "motions" / f"{job[1]['id']}.npz", **mot)
    return job[0], info, scenes


def _j(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True); ap.add_argument("--gait-bank", required=True)
    ap.add_argument("--take-split", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=6); ap.add_argument("--tries", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out); jobs = []
    for d in sorted(Path(a.bundle).iterdir()):
        if not (d / "windows.jsonl").exists():
            continue
        (out / d.name / "motions").mkdir(parents=True, exist_ok=True)
        jobs += [(d.name, json.loads(l)) for l in open(d / "windows.jsonl")]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} windows", flush=True)
    import multiprocessing as mp
    files = {}; S = collections.defaultdict(collections.Counter); t = time.time()
    with mp.get_context("fork").Pool(a.jobs, initializer=init, initargs=(a,)) as pool:
        for k, (src, info, scenes) in enumerate(pool.imap_unordered(run, jobs, chunksize=2)):
            if src not in files:
                files[src] = {x: open(out / src / f"{x}.jsonl", "w") for x in ("scenes", "windows")}
            files[src]["windows"].write(json.dumps(info, default=_j) + "\n")
            for fam in info.get("families", []):
                S[fam]["windows"] += 1
                S[fam]["removed_c0"] += int(bool(info.get("reasons")))
            for s in scenes:
                files[src]["scenes"].write(json.dumps(s, default=_j) + "\n")
                S[s["family"]]["scenes"] += 1; S[s["family"]]["verified"] += int(s["verified"])
                S[s["family"]][f"verified_{s['split']}"] += int(s["verified"])
                S[s["family"]]["feasible_clear"] += int(bool(s["verified"] and s["tracked"] and s["tracked_clear"] is not None
                                                             and s["tracked_clear"] >= 0))
            if k % 100 == 0:
                print(f"{k}/{len(jobs)} {time.time() - t:.0f}s", flush=True)
    for F in files.values():
        for h in F.values():
            h.close()
    summ = dict(windows=len(jobs), by_family={f: dict(v) for f, v in sorted(S.items())}, seconds=round(time.time() - t))
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    json.dump(dict(schema="cos-scenes-e7-short", scene_folders=[str(out / s) for s in sorted(files)],
                   frame="event_direction", acceptance="COS + realism", log="docs E1/LOG.md (E7)"),
              open(out / "manifest.json", "w"), indent=1)
    print("DONE", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
