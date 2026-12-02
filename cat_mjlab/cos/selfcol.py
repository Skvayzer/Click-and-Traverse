# Copied from the eval-more-scenes harness (BlinkMimic clone, branch e5-eval, tools/e5_selfcol.py at 253a45a) for the COS v3
# data gates and the planner losses (docs/cos_natural_motion.md). Keep both copies identical in behaviour.
"""Self-penetration of the 35-primitive collision proxy (eval-more-scenes, user request 2026-12-02).

BlinkMimic disables robot self-collision (g1_constants: "Self-collisions disabled") and the unified robot gives only the proxy
obstacle contact, so nothing in the E5 loop, the COS synthesis or e5_score stops a limb from passing through another one.
This module measures it on the same proxy the obstacle metric uses (cat_mjlab collision-proxy-proposal-20260916: 11 boxes,
22 capsules, 2 hand spheres on the training model's links), for any qpos [N, 36] of the training model.

Pairs: all primitive pairs except (1) the same body, (2) bodies within MAX_HOPS joints of each other in the kinematic tree
(adjacent links' capsules overlap by construction at the joints), (3) pairs that already overlap by more than the tolerance in
the default standing pose (structural overlaps). The excluded pairs are listed by `pair_report()`.
Distances: sphere-sphere / sphere-capsule / capsule-capsule exact; box-sphere and box-capsule exact (cat_mjlab.collision);
box-box the separating-axis value (exact penetration depth along the best axis when overlapping, a lower bound when apart).
depth = max(0, -separation). Two rules: raw (any pair deeper than TOL = 1 cm; as specified by the user, saturated because the
proxy is an obstacle envelope) and calibrated (any pair deeper than TOL + its 99.9th-percentile depth in LAFAN1 neutral walking).
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

MAX_HOPS = 3
TOL = 0.01
DEFAULT_QPOS = [0, 0, 0.8, 1, 0, 0, 0, -0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0,
                0.2, 0.3, 0, 1.28, 0, 0, 0, 0.2, -0.3, 0, 1.28, 0, 0, 0]


def _seg_seg(p1, q1, p2, q2, eps=1e-9):
    """Closest distance between segments [.., 3] (Ericson, Real-Time Collision Detection 5.1.9), batched."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1); e = (d2 * d2).sum(-1); f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1); b = (d1 * d2).sum(-1)
    # gradient-safe: the denominators of unselected torch.where branches are replaced by 1 (not clamped to eps), so
    # zero-length segments (spheres) give finite gradients; the values are those of the plain formula
    denom = a * e - b * b
    one = torch.ones_like(a)
    s = torch.where(denom > eps, ((b * f - c * e) / torch.where(denom > eps, denom, one)).clamp(0, 1), torch.zeros_like(a))
    t = torch.where(e > eps, (b * s + f) / torch.where(e > eps, e, one), torch.zeros_like(a))
    t_c = t.clamp(0, 1)
    s = torch.where(((t < 0) | (t > 1)) & (a > eps), ((b * t_c - c) / torch.where(a > eps, a, one)).clamp(0, 1),
                    torch.where(a > eps, s, ((-c) * 0).clamp(0, 1)))
    t = t_c
    c1 = p1 + d1 * s[..., None]; c2 = p2 + d2 * t[..., None]
    sq = ((c1 - c2) ** 2).sum(-1)
    return torch.where(sq > 1e-16, torch.where(sq > 1e-16, sq, one).sqrt(), torch.zeros_like(sq))


class SelfCollision:
    def __init__(self, G, calib=None):
        from cat_mjlab.collision import box_box_separation, capsule_box_separation, sphere_box_separation
        self.G, self.bbs, self.cbs, self.sbs = G, box_box_separation, capsule_box_separation, sphere_box_separation
        c = G.compiled; dev = G.device
        S = G.n_shapes
        kind = [""] * S
        for k, idx in c["indices"].items():
            for i in idx.tolist():
                kind[i] = k
        self.kind = kind
        body = c["body_ids"].cpu().numpy()
        parent = G.model.body_parentid
        def chain(b):
            out = [b]
            while b > 0:
                b = int(parent[b]); out.append(b)
            return out
        def hops(b1, b2):
            c1, c2 = chain(b1), chain(b2)
            common = next(x for x in c1 if x in c2)
            return c1.index(common) + c2.index(common)
        pairs, self.excluded = [], []
        for i, j in itertools.combinations(range(S), 2):
            if body[i] == body[j]:
                self.excluded.append((i, j, "same body")); continue
            h = hops(int(body[i]), int(body[j]))
            if h <= MAX_HOPS:
                self.excluded.append((i, j, f"{h} hops")); continue
            pairs.append((i, j))
        self.pairs = torch.tensor(pairs, device=dev, dtype=torch.long)
        # structural overlaps in the default standing pose
        d0 = self.pair_separation(torch.tensor([DEFAULT_QPOS], dtype=torch.float32, device=dev))[0]
        keep = d0 > -TOL
        for (i, j), v in zip(pairs, d0.tolist()):
            if v <= -TOL:
                self.excluded.append((i, j, f"overlaps {-v:.3f} m in the default pose"))
        self.pairs = self.pairs[keep]
        # calibration (tools/e5_selfcol_diag.py): per-pair 99.9th-percentile depth in LAFAN1 neutral walking (G1 retarget).
        # The proxy is a conservative obstacle envelope (10 cm hand spheres, torso box), so the raw > 1 cm rule flags ~81 % of
        # neutral walking frames; the calibrated rule flags only depth beyond the neutral human range: depth > TOL + p99.9.
        self.tol = torch.full((len(self.pairs),), TOL, device=dev)
        self.calibrated = False
        if calib:
            import json, os
            if os.path.exists(calib):
                cj = json.load(open(calib)); m = dict(zip(cj["names"], cj["walk_p999"]))
                self.tol = torch.tensor([TOL + m.get(self.pair_name(k), 0.0) for k in range(len(self.pairs))], device=dev)
                self.calibrated = True

    def pair_report(self):
        n = self.G.shape_names
        return dict(n_pairs=int(len(self.pairs)), max_hops=MAX_HOPS, tol_m=TOL,
                    excluded=[f"{n[i]}|{n[j]}: {why}" for i, j, why in self.excluded if "hops" not in why and why != "same body"],
                    excluded_counts=dict(same_body=sum(w == "same body" for *_, w in self.excluded),
                                         hops=sum("hops" in w for *_, w in self.excluded),
                                         default_pose=sum("default" in w for *_, w in self.excluded)))

    def pair_separation(self, qpos, pairs=None):
        """[N, P] separation per pair (negative = penetration)."""
        world, _ = self.G.primitives(qpos)
        return self.separation_world(world, pairs)

    def separation_world(self, world, pairs=None):
        """[N, P] separation per pair from world primitives (G.primitives(qpos)[0]: centers, rotations, endpoints)."""
        pairs = self.pairs if pairs is None else pairs
        c = self.G.compiled
        cen, rot, ends = world["centers"], world["rotations"], world["endpoints"]
        rad, half = c["radii"], c["half_sizes"]
        dev = cen.device
        N = len(cen)
        if not torch.is_tensor(pairs):
            pairs = torch.tensor(pairs, device=dev, dtype=torch.long)
        out = torch.empty((N, len(pairs)), device=dev)
        K = {"sphere": 0, "capsule": 1, "box": 2}
        kid = torch.tensor([K[k] for k in self.kind], device=dev)
        ki, kj = kid[pairs[:, 0]], kid[pairs[:, 1]]
        # order each pair so that kind(i) <= kind(j)
        swap = ki > kj
        I = torch.where(swap, pairs[:, 1], pairs[:, 0]); J = torch.where(swap, pairs[:, 0], pairs[:, 1])
        ki, kj = kid[I], kid[J]
        def seg(ix):          # spheres as zero-length segments
            return ends[:, ix, 0], ends[:, ix, 1]
        for a_, b_ in ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)):
            m = (ki == a_) & (kj == b_)
            if not m.any():
                continue
            ii, jj = I[m], J[m]
            if b_ <= 1:
                pi, qi = (cen[:, ii], cen[:, ii]) if a_ == 0 else seg(ii)
                pj, qj = (cen[:, jj], cen[:, jj]) if b_ == 0 else seg(jj)
                s = _seg_seg(pi, qi, pj, qj) - rad[ii][None] - rad[jj][None]
            elif a_ == 0:
                s = self.sbs(cen[:, ii], rad[ii][None], cen[:, jj], rot[:, jj], half[jj][None])
            elif a_ == 1:
                e = ends[:, ii]
                s = self.cbs(e[:, :, 0], e[:, :, 1], rad[ii][None], cen[:, jj], rot[:, jj], half[jj][None])
            else:
                s = self.bbs(cen[:, ii], rot[:, ii], half[ii][None], cen[:, jj], rot[:, jj], half[jj][None])
            out[:, m] = s
        return out

    def depth(self, qpos, chunk=4096):
        """per frame: max raw depth [N], its pair [N], max calibrated excess (depth - tol + TOL, so > TOL = flagged) [N],
        its pair [N]."""
        qpos = torch.as_tensor(np.asarray(qpos), dtype=torch.float32, device=self.G.device)
        d, w, e, we = [], [], [], []
        for a in range(0, len(qpos), chunk):
            dep = (-self.pair_separation(qpos[a:a + chunk])).clamp_min(0)
            v, i = dep.max(-1); d.append(v); w.append(i)
            x, j = (dep - self.tol[None] + TOL).max(-1); e.append(x.clamp_min(0)); we.append(j)
        f = lambda z: torch.cat(z).cpu().numpy()  # noqa: E731
        return f(d), f(w), f(e), f(we)

    def pair_name(self, k):
        i, j = self.pairs[int(k)].tolist(); n = self.G.shape_names
        return f"{n[i]}|{n[j]}"

    def summary(self, qpos):
        """dict(selfpen = max depth > TOL, selfpen_max_m, selfpen_s (frames over TOL x 0.02 s), selfpen_pair)."""
        if len(qpos) == 0:
            return dict(selfpen_raw=False, selfpen_raw_max_m=0.0, selfpen=False, selfpen_excess_m=0.0, selfpen_s=0.0,
                        selfpen_pair=None)
        d, w, e, we = self.depth(qpos)
        k, j = int(d.argmax()), int(e.argmax())
        return dict(selfpen_raw=bool(d.max() > TOL), selfpen_raw_max_m=round(float(d.max()), 4),
                    selfpen_raw_pair=self.pair_name(w[k]) if d.max() > TOL else None,
                    selfpen=bool(e.max() > TOL), selfpen_excess_m=round(float(max(0.0, e.max() - TOL)), 4),
                    selfpen_s=round(float((e > TOL).sum() * 0.02), 2), selfpen_pair=self.pair_name(we[j]) if e.max() > TOL else None,
                    selfpen_calibrated=self.calibrated)
