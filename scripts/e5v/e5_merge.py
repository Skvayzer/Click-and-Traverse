"""Merge e5_closed_loop.py part runs (--offset/--limit over the same scene list, same settings) into one run directory.
  python tools/e5_merge.py --out DIR PART1 PART2 ...   (parts in scene order)"""
import argparse, json, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("parts", nargs="+"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
per, R, P, S = [], [], [], []
for d in a.parts:
    per += json.load(open(os.path.join(d, "per_scene.json")))
    R.append(np.load(os.path.join(d, "rollouts.npz")))
    S.append(json.load(open(os.path.join(d, "summary.json"))))
    if os.path.exists(os.path.join(d, "replans.npz")):
        P.append(np.load(os.path.join(d, "replans.npz")))
T = max(r["qpos"].shape[0] for r in R)
pad = lambda x: np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)]) if len(x) < T else x  # noqa: E731
padb = lambda x: np.concatenate([x, np.zeros((T - len(x),) + x.shape[1:], bool)]) if len(x) < T else x  # noqa: E731
np.savez_compressed(os.path.join(a.out, "rollouts.npz"), qpos=np.concatenate([pad(r["qpos"]) for r in R], 1),
                    alive=np.concatenate([padb(r["alive"]) for r in R], 1), ref_root=np.concatenate([pad(r["ref_root"]) for r in R], 1),
                    body_err=np.concatenate([pad(r["body_err"]) for r in R], 1), scenes=np.concatenate([r["scenes"] for r in R]))
if P:
    n = min(len(p["step"]) for p in P)
    np.savez_compressed(os.path.join(a.out, "replans.npz"), step=P[0]["step"][:n], **{k: np.concatenate([p[k][:n] for p in P], 1) for k in ("P", "s", "best", "clear", "active")})
if all(os.path.exists(os.path.join(d, "plans.npz")) for d in a.parts):          # --save_plans parts
    Q = [np.load(os.path.join(d, "plans.npz")) for d in a.parts]
    cb = [q["contact_box"] for q in Q]; Tq = max(len(x) for x in cb)
    pl = dict(goal_xy=np.concatenate([q["goal_xy"] for q in Q]), start_xy=np.concatenate([q["start_xy"] for q in Q]),
              scenes=np.concatenate([q["scenes"] for q in Q]), spacing=Q[0]["spacing"], control_dt=Q[0]["control_dt"],
              contact_box=np.concatenate([np.concatenate([x, np.full((Tq - len(x),) + x.shape[1:], -1, x.dtype)]) for x in cb], 1),
              guide_xy=np.concatenate([q["guide_xy"] for q in Q]),
              guide_off=np.concatenate([[0]] + [q["guide_off"][1:] + sum(int(r["guide_off"][-1]) for r in Q[:i]) for i, q in enumerate(Q)]))
    if "step" in Q[0]:
        n = min(len(q["step"]) for q in Q)
        pl.update(step=Q[0]["step"][:n], **{k: np.concatenate([q[k][:n] for q in Q], 1)
                                            for k in ("P", "best", "clear", "active", "kq", "score", "gyaw", "origin", "key")})
    np.savez_compressed(os.path.join(a.out, "plans.npz"), **pl)
json.dump(per, open(os.path.join(a.out, "per_scene.json"), "w"), indent=1)
summ = {k: round(float(np.mean([r[k] for r in per])), 4) for k in ("clean_c4", "goal_c4", "contact", "hand_contact", "failed", "fall")}
summ.update(n=len(per), wall_s=sum(s["wall_s"] for s in S), args=dict(S[0]["args"], offset=0, limit=0), parts=a.parts)
pl = [s["planner"] for s in S if s.get("planner")]
if pl:
    w = np.array([p["replans"] for p in pl], float)
    summ["planner"] = dict(replans=int(w.sum()), all_samples_collide=round(float(np.average([p["all_samples_collide"] for p in pl], weights=w)), 4),
                           plan_ms_median=round(float(np.median([p["plan_ms_median"] for p in pl])), 1), note="merged parts")
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k not in ("args", "parts")}))
