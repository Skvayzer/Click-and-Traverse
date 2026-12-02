#!/usr/bin/env python3
"""S4 (docs/cos_natural_motion.md): BlinkMimic tracker motions from the S2-B clean COS v3 windows, with the planner-like
augmentations of the S4 pre-registration.

  python scripts/nat_bm_export.py --manifest v3B/scenes_v3/manifest.json --take-split v3B/scenes_v3/take_split_v3.json \
      --test200 /l/.../cos/splits_v2/test200.jsonl --out motions_v3B [--kf10 0.3 --kink 0.5 --slow 1 --seed 0]

Base: one file per unique window with >= 1 kept (verified) scene, split by take (take_split_v3), qpos [T, 36] at 50 Hz,
same format as scripts/cos_bm_export.py (motions_v1). No take of test-200 may land in train or val (asserted).
Augmented copies (train only, suffixes):
  __kf  the window sampled at 10 Hz and Catmull-Rom upsampled back to 50 Hz in the planner's 35-d pose space (pos, yaw,
        roll, pitch, joints), exactly the closed loop's reconstruction of a planner chunk; a share --kf10 of the windows;
        half of them (--kink) also get replan kinks:
  __kk  every 1 s (random phase) the root jumps to a new offset (x, y uniform +-3 cm, yaw +-5 deg, mean-reverting: the
        offset is redrawn, not accumulated), blended in over tau ~ U[0.1, 0.25] s (smoothstep), i.e. frame-to-frame pelvis velocity
        jumps up to ~0.4 m/s like a replan;
  __sl  time-warped slow walks: windows of the 'open' family (walks) slowed by a factor that brings their mean pelvis
        speed to U[0.25, 0.5] m/s (factor <= 2.5; skipped when already slower), re-sampled at 50 Hz in pose space.
Writes OUT/summary.json (clips and hours per split and per augmentation).
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from cat_mjlab.planner.data import chunk_qpos, euler_zyx  # noqa: E402
from cos_splits import take_of  # noqa: E402


def pose35(qpos):
    q = torch.as_tensor(qpos, dtype=torch.float64)
    roll, pitch, yaw = euler_zyx(q[:, 3:7])
    yaw = torch.as_tensor(np.unwrap(yaw.numpy()))
    return torch.cat((q[:, :3], yaw[:, None], roll[:, None], pitch[:, None], q[:, 7:]), 1)


def to_qpos(p):
    return chunk_qpos(p).numpy().astype(np.float32)


def catmull_rom(k, up):
    m = torch.cat((k[1:2] - k[0:1], 0.5 * (k[2:] - k[:-2]), k[-1:] - k[-2:-1]), 0)
    u = torch.arange(up, dtype=k.dtype) / up
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    seg = h00[:, None] * k[:-1, None] + h10[:, None] * m[:-1, None] + h01[:, None] * k[1:, None] + h11[:, None] * m[1:, None]
    return torch.cat((seg.reshape(-1, k.shape[-1]), k[-1:]), 0)


def kf10(p):
    T = len(p); n = (T - 1) // 5 * 5 + 1
    return catmull_rom(p[:n:5], 5)


def kinks(p, rng):
    T = len(p); t = np.arange(T) * 0.02
    off = np.zeros((T, 3)); cur = np.zeros(3)
    for tk in np.arange(rng.uniform(0, 1.0), t[-1], 1.0):
        new = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), np.deg2rad(rng.uniform(-5, 5))])
        tau = rng.uniform(0.1, 0.25)
        s = np.clip((t - tk) / tau, 0, 1); s = s * s * (3 - 2 * s)
        off += (new - cur)[None] * s[:, None]; cur = new
    q = p.clone()
    q[:, 0] += torch.as_tensor(off[:, 0]); q[:, 1] += torch.as_tensor(off[:, 1]); q[:, 3] += torch.as_tensor(off[:, 2])
    return q


def slow(p, rng):
    v = float(np.linalg.norm(np.diff(p[:, :2].numpy(), axis=0), axis=1).mean() / 0.02)
    target = rng.uniform(0.25, 0.5)
    if v <= target:
        return None
    f = min(2.5, v / target)
    T = len(p); tn = np.arange(0, (T - 1), 1.0 / f)
    i0 = np.floor(tn).astype(int); w = torch.as_tensor(tn - i0)[:, None]
    i1 = np.minimum(i0 + 1, T - 1)
    return p[i0] * (1 - w) + p[i1] * w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--take-split", required=True)
    ap.add_argument("--test200", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--kf10", type=float, default=0.3); ap.add_argument("--kink", type=float, default=0.5)
    ap.add_argument("--slow", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-seconds", type=float, default=2.0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    man = json.load(open(a.manifest)); takes = json.load(open(a.take_split))
    t200 = {json.loads(l)["take"] for l in open(a.test200)}
    win = {}
    for folder in man["scene_folders"]:
        for line in open(Path(folder) / "scenes.jsonl"):
            s = json.loads(line)
            if not s.get("verified", True):
                continue
            take = take_of(s["clip"])
            w = win.setdefault(s["window"], dict(folder=folder, source=s["source"], families=set(), take=take,
                                                 split=takes.get(take)))
            w["families"].update(s.get("families") or [s["family"]])
    out = Path(a.out)
    S = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    F = collections.defaultdict(collections.Counter)
    leaks = [n for n, w in win.items() if w["take"] in t200 and w["split"] != "test"]
    assert not leaks, f"test-200 takes outside the test split: {leaks[:5]}"
    missing = sum(w["split"] is None for w in win.values())
    for name in sorted(win):
        w = win[name]
        if w["split"] is None:
            continue
        d = np.load(Path(w["folder"]) / "motions" / f"{name}.npz")
        q = d["M"].astype(np.float32)
        if len(q) * 0.02 < a.min_seconds:
            continue
        sp = w["split"]; (out / sp).mkdir(parents=True, exist_ok=True)
        meta = dict(fps=np.float32(50.0), dz=np.float32(d["dz"] if "dz" in d.files else 0.0), take=w["take"], source=w["source"],
                    families=json.dumps(sorted(w["families"])))

        def save(tag, qq):
            np.savez_compressed(out / sp / f"{name}{tag}.npz", qpos=qq, aug=tag or "base", **meta)
            S[sp][tag or "base"][0] += 1; S[sp][tag or "base"][1] += len(qq)

        save("", q)
        for f in w["families"]:
            F[sp][f] += 1
        if sp != "train":
            continue
        p = pose35(q)
        if rng.random() < a.kf10:
            pk = kf10(p)
            if rng.random() < a.kink:
                save("__kk", to_qpos(kinks(pk, rng)))
            else:
                save("__kf", to_qpos(pk))
        if a.slow and "open" in w["families"]:
            ps = slow(p, rng)
            if ps is not None:
                save("__sl", to_qpos(ps))
    summ = dict(missing_split_windows=missing, test200_takes=len(t200), args=vars(a),
                splits={sp: {k: dict(clips=v[0], hours=round(v[1] * 0.02 / 3600, 3)) for k, v in d.items()} for sp, d in S.items()},
                windows_by_family={sp: dict(c) for sp, c in F.items()})
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ["splits"]), "missing split:", missing)


if __name__ == "__main__":
    main()
