"""Foot-lock the COS v3 motion windows (docs/cos_natural_motion.md, S3 fallback). NOT to be run on the data without the
user's OK (PI decision 2026-12-03: code + unit tests only until S3 seed 1 is in).

  python scripts/nat_footlock.py --src ~/nat_data/natural/v3B/scenes_v3 --out OUT [--sample 20] [--workers 8]

Writes OUT/<source>/motions/<window>.npz with M replaced by the foot-locked motion (the input kept as M_in; D, tracked, dz
copied), copies each scenes.jsonl, and writes OUT/footlock.jsonl: per window skate before/after (cos_v3.motion_gates, the
S2 audit / S3 gate metric), self-penetration excess before/after, mean / max joint change, max pelvis shift.
--sample N processes N random windows only (a check of the settings, no tree written unless --write-sample).
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

FL = None


def _init(cfg):
    global FL
    import torch
    torch.set_num_threads(1)
    import cos_v3
    from cat_mjlab.cos.footlock import FootLockConfig, FootLocker
    cos_v3._init()
    FL = FootLocker(G=cos_v3.G, cfg=FootLockConfig(**cfg))


def _one(job):
    import cos_v3
    src, dst = job
    d = dict(np.load(src))
    M = d["M"].astype(np.float64)
    out, info = FL(M)
    g0, g1 = cos_v3.motion_gates(M), cos_v3.motion_gates(out)
    if dst is not None:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        d["M_in"] = d["M"]; d["M"] = out.astype(d["M"].dtype)
        np.savez(dst, **d)
    return dict(window=Path(src).stem, source=Path(src).parent.parent.name, frames=len(M),
                skate_in=g0["skate"], skate_out=g1["skate"], selfpen_in=g0["selfpen_excess_max"],
                selfpen_out=g1["selfpen_excess_max"], selfpen_run_in=g0["selfpen_run"], selfpen_run_out=g1["selfpen_run"],
                rejected=info["rejected"], dq_mean=round(info["dq_mean"], 5), dq_max=round(info["dq_max"], 4), dr_max=round(info["dr_max"], 4))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True); p.add_argument("--out", required=True)
    p.add_argument("--sample", type=int, default=0); p.add_argument("--write-sample", action="store_true")
    p.add_argument("--workers", type=int, default=4); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=300); p.add_argument("--w-pose", type=float, default=0.05)
    p.add_argument("--w-root", type=float, default=0.05); p.add_argument("--w-smooth", type=float, default=0.2)
    a = p.parse_args()
    src, out = Path(a.src).expanduser(), Path(a.out).expanduser()
    files = sorted(src.glob("*/motions/*.npz"))
    if a.sample:
        files = [files[i] for i in np.random.default_rng(a.seed).choice(len(files), min(a.sample, len(files)), replace=False)]
    write = not a.sample or a.write_sample
    jobs = [(str(f), str(out / f.relative_to(src)) if write else None) for f in files]
    cfg = dict(iters=a.iters, w_pose=a.w_pose, w_root=a.w_root, w_smooth=a.w_smooth)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfg,)) as ex, open(out / "footlock.jsonl", "w") as fo:
        for r in ex.map(_one, jobs, chunksize=4):
            rows.append(r); fo.write(json.dumps(r) + "\n")
    if write and not a.sample:
        for s in src.glob("*/scenes.jsonl"):
            (out / s.parent.name).mkdir(parents=True, exist_ok=True); shutil.copy(s, out / s.parent.name / "scenes.jsonl")
    k = lambda n: np.array([r[n] for r in rows], float)
    summ = dict(windows=len(rows), cfg=cfg, rejected=int(sum(r["rejected"] for r in rows)), skate_in_median=float(np.median(k("skate_in"))),
                skate_out_median=float(np.median(k("skate_out"))),
                selfpen_excess_in_median=float(np.median(k("selfpen_in"))), selfpen_excess_out_median=float(np.median(k("selfpen_out"))),
                dq_mean_median=float(np.median(k("dq_mean"))), dq_max_p90=float(np.percentile(k("dq_max"), 90)),
                dr_max_p90=float(np.percentile(k("dr_max"), 90)))
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
