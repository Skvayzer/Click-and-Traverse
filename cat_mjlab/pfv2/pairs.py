"""Pair sets: the (frame, primitive) pairs of one motion that a term of the objective sums over, with range culling
against a batch of boxes and exact clearance per (pair, box) row (geom.py functions). Used by Stage 2 / SVGD / explain."""
from __future__ import annotations

import numpy as np
import torch

from .geom import body_box_signed, capsule_signed, sphere_signed

KINDS = ("sphere", "capsule", "box")


class PairSet:
    def __init__(self, geom, world, mask, frames=None):
        """world: primitives dict of the motion; mask [T, S] bool (None = all); frames: subset of frames (e.g. 25 Hz)."""
        c = geom.compiled; idx = c["indices"]
        T, S = world["centers"].shape[:2]
        m = torch.ones(T, S, dtype=torch.bool) if mask is None else torch.as_tensor(mask, dtype=torch.bool).clone()
        if frames is not None:
            keep = torch.zeros(T, dtype=torch.bool); keep[torch.as_tensor(frames)] = True
            m &= keep[:, None]
        loc = c["local_endpoints"]
        self.k = {}
        for kind in KINDS:
            ids = idx[kind]
            sel = torch.zeros(S, dtype=torch.bool)
            if len(ids):
                sel[ids] = True
            f, s = torch.nonzero(m & sel[None], as_tuple=True)
            d = dict(f=f, s=s)
            if kind == "sphere":
                d["p"] = world["centers"][f, s]; d["r"] = c["radii"][s].float()
                d["bc"], d["br"] = d["p"], d["r"]
            elif kind == "capsule":
                d["e0"] = world["endpoints"][f, s, 0]; d["e1"] = world["endpoints"][f, s, 1]; d["r"] = c["radii"][s].float()
                d["bc"] = 0.5 * (d["e0"] + d["e1"]); d["br"] = 0.5 * (d["e1"] - d["e0"]).norm(dim=-1) + d["r"]
            else:
                d["c"] = world["centers"][f, s]; d["R"] = world["rotations"][f, s]; d["h"] = c["half_sizes"][s].float()
                d["bc"], d["br"] = d["c"], d["h"].norm(dim=-1)
            self.k[kind] = d
        self.n = sum(len(d["f"]) for d in self.k.values())

    def rows(self, box_c, box_rb, cut):
        """Per kind (pair idx, box idx) with |centre - box centre| <= pair reach + box bound radius + cut."""
        out = {}
        bc = box_c.detach(); rb = box_rb.detach()
        for kind, d in self.k.items():
            if not len(d["f"]):
                continue
            ps, bs = [], []
            for a in range(0, len(d["f"]), 4096):
                dist = torch.cdist(d["bc"][a:a + 4096], bc)
                ok = dist <= d["br"][a:a + 4096, None] + rb[None] + cut
                p, b = torch.nonzero(ok, as_tuple=True)
                ps.append(p + a); bs.append(b)
            p, b = torch.cat(ps), torch.cat(bs)
            if len(p):
                out[kind] = (p, b)
        return out

    def clear(self, rows, c, R, h, leaf=False):
        """Clearance per row, concatenated over kinds; returns (s [N], box idx [N], pair kind/idx list, leaves)."""
        vals, boxes, meta, leaves = [], [], [], []
        for kind, (p, b) in rows.items():
            d = self.k[kind]
            if kind == "sphere":
                x = d["p"][p]
                if leaf:
                    x = x.detach().clone().requires_grad_(True); leaves.append((kind, p, [x]))
                v = sphere_signed(x, d["r"][p], c[b], R[b], h[b])
            elif kind == "capsule":
                e0, e1 = d["e0"][p], d["e1"][p]
                if leaf:
                    e0 = e0.detach().clone().requires_grad_(True); e1 = e1.detach().clone().requires_grad_(True)
                    leaves.append((kind, p, [e0, e1]))
                v = capsule_signed(e0, e1, d["r"][p], c[b], R[b], h[b])
            else:
                x, Rx = d["c"][p], d["R"][p]
                if leaf:
                    x = x.detach().clone().requires_grad_(True); Rx = Rx.detach().clone().requires_grad_(True)
                    leaves.append((kind, p, [x, Rx]))
                v = body_box_signed(x, Rx, d["h"][p], c[b], R[b], h[b])
            vals.append(v); boxes.append(b); meta.append((kind, p))
        if not vals:
            return torch.zeros(0), torch.zeros(0, dtype=torch.long), meta, leaves
        return torch.cat(vals), torch.cat(boxes), meta, leaves
