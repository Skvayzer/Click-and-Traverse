#!/usr/bin/env python3
"""S4 (docs/cos_natural_motion.md): export the self-collision pairs of the evaluation rule as MuJoCo contact pairs for the
BlinkMimic tracker (BM_SELFCOL_PAIRS, blinkmimic g1/unified.py).

Every pair of cat_mjlab.cos.selfcol.SelfCollision (non-adjacent proxy primitives, > MAX_HOPS joints apart, not overlapping in
the default pose) whose calibrated tolerance is the bare TOL (it never overlaps in LAFAN1 neutral walking: 99.9th-percentile
depth 0) becomes an explicit MuJoCo pair `proxy_<a>` / `proxy_<b>` with margin 0. Pairs the conservative proxy envelope
overlaps in normal walking (elbow-torso, hand-hip, ...) stay contact-free: a hard contact there would push the arms out of a
natural swing. (A per-pair tolerance via gap/negative margin does not work: MuJoCo ignores a gap above the margin and
mujoco_warp rejects non-zero pair margins with MULTICCD.) `gap` in the output is the evaluation tolerance, for reference.

  python scripts/nat_selfcol_pairs.py --calib selfcol_walk_calibration.json --out selfcol_pairs.json [--max-gap 0.0101]
"""
import argparse
import json

import torch

from cat_mjlab.cos.selfcol import MAX_HOPS, TOL, SelfCollision
from cat_mjlab.exact_geometry import ExactGeometry

ap = argparse.ArgumentParser()
ap.add_argument("--calib", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-gap", type=float, default=0.0101)
a = ap.parse_args()
G = ExactGeometry("cpu")
sc = SelfCollision(G, calib=a.calib)
assert sc.calibrated, "calibration file not applied"
n = G.shape_names
pairs, dropped = [], []
for k, (i, j) in enumerate(sc.pairs.tolist()):
    gap = float(sc.tol[k])
    (pairs if gap <= a.max_gap else dropped).append(dict(a=f"proxy_{n[i]}", b=f"proxy_{n[j]}", gap=round(gap, 5)))
json.dump(dict(rule=f"SelfCollision pairs (max_hops {MAX_HOPS}, tol {TOL}) with calibrated gap <= {a.max_gap} m",
               calib=a.calib, n_pairs=len(pairs), n_dropped=len(dropped), pairs=pairs, dropped=dropped),
          open(a.out, "w"), indent=0)
print(f"{len(pairs)} pairs, {len(dropped)} dropped (gap > {a.max_gap} m); gaps: min {min(p['gap'] for p in pairs):.3f} "
      f"median {sorted(p['gap'] for p in pairs)[len(pairs) // 2]:.3f} max {max(p['gap'] for p in pairs):.3f}")
