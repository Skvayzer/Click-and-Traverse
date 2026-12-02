"""Spec D: shared differentiable setup (Neon idea §1.1).

Boxes theta_k = (c_k in R^3, h_k in R^3_+, psi_k, w_k >= 0); in box k's frame u = R_z(psi_k)^T (x - c_k) the exact signed
distance is
    d_k(x) = |max(|u| - h_k, 0)|_2 + min(max_i(|u_i| - h_k,i), 0).
Signed clearance of body primitive s to box k: s_{s,k}(q) = d_k(p_s(q)) - r_s over the 35 proxy primitives
(cat_mjlab/collision PROPOSAL; poses from TorchFK):
    sphere  (2 hands)   p_s = sphere centre, r_s = radius: exactly d_k(p_s) - r_s
    capsule (22 links)  p_s = the point of the segment where d_k is smallest (d_k is convex, so this is a 1-D convex
                        minimum, computed exactly: outside the box the closed-form segment-box distance, inside the box
                        the minimum of the piecewise-linear interior SDF over its kink candidates); minus r_s
    box     (11 links)  the body box has no single point: signed box-box separation by the separating-axis test, the same
                        geometry synth.verify uses (exact penetration depth when overlapping; a lower bound of the
                        distance when apart, so clearances are conservative)
Repulsive potential phi(u) = 1/3 max(0, rho - u)^3 (C^2, zero for u >= rho).
All functions are torch and differentiable in the box parameters and the primitive poses.
"""
from __future__ import annotations

import numpy as np
import torch

from ..collision import box_box_separation, segment_box_squared_distance_local


def rotz_t(psi):
    """R_z(psi) [..., 3, 3] (torch)."""
    c, s = torch.cos(psi), torch.sin(psi)
    z, o = torch.zeros_like(psi), torch.ones_like(psi)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def box_sdf_local(u, h):
    """Neon's exact SDF in the box frame: |max(|u| - h, 0)| + min(max(|u| - h), 0)."""
    q = u.abs() - h
    return torch.linalg.vector_norm(q.clamp_min(0), dim=-1) + q.amax(-1).clamp_max(0)


def to_local(x, c, R):
    """u = R^T (x - c); x [..., 3], c [..., 3], R [..., 3, 3]."""
    return torch.einsum("...ji,...j->...i", R, x - c)


def phi(u, rho):
    return (rho - u).clamp_min(0) ** 3 / 3.


def dphi(u, rho):
    return -(rho - u).clamp_min(0) ** 2


def _segment_interior_min(a, b, h):
    """min over t in [0, 1] of the interior SDF max_i(|u_i| - h_i) along u(t) = a + t (b - a) (box frame); exact:
    the function is convex piecewise linear in t, so its minimum is at an end point or a kink (u_i = 0, or two of the
    six affine pieces +-u_i - h_i equal)."""
    d = b - a
    cand = [torch.zeros_like(a[..., 0]), torch.ones_like(a[..., 0])]
    safe = lambda x: torch.where(x.abs() > 1e-12, x, torch.full_like(x, 1e-12))
    for i in range(3):
        cand.append(-a[..., i] / safe(d[..., i]))
    for i in range(3):
        for j in range(i + 1, 3):
            for si in (1., -1.):
                for sj in (1., -1.):
                    # si (a_i + t d_i) - h_i = sj (a_j + t d_j) - h_j
                    num = sj * a[..., j] - h[..., j] - si * a[..., i] + h[..., i]
                    den = si * d[..., i] - sj * d[..., j]
                    cand.append(num / safe(den))
    t = torch.stack(cand, -1).clamp(0, 1)                                  # [..., 17]
    u = a[..., None, :] + t[..., :, None] * d[..., None, :]                # [..., 17, 3]
    return (u.abs() - h[..., None, :]).amax(-1).amin(-1)


def capsule_signed(e0, e1, r, c, R, h):
    """Signed clearance of capsule (e0, e1, r) to box (c, R, h): min over the segment of d_k minus r. Broadcasts."""
    a, b = to_local(e0, c, R), to_local(e1, c, R)
    a, b, hh = torch.broadcast_tensors(a, b, h)
    sq = segment_box_squared_distance_local(a, b, hh)
    outside = sq > 1e-12
    dist = torch.sqrt(torch.where(outside, sq, torch.ones_like(sq)))
    inner = _segment_interior_min(a, b, hh)
    return torch.where(outside, dist, inner) - r


def sphere_signed(p, r, c, R, h):
    return box_sdf_local(to_local(p, c, R), h) - r


def box_box_sat(center, rotation, half_size, box_center, box_rotation, box_half_size, *, parallel_axis_epsilon=1e-7):
    """cat_mjlab.collision.box_box_separation (separating-axis value; same formula and values) with a clamped square
    root on the 9 edge-cross axes so that exactly parallel axes (equal yaws) give finite gradients."""
    relative = torch.einsum("...ji,...jk->...ik", rotation, box_rotation)
    translation = torch.einsum("...ji,...j->...i", rotation, box_center - center)
    absolute = relative.abs()
    first = translation.abs() - half_size - torch.einsum("...ij,...j->...i", absolute, box_half_size)
    second = torch.einsum("...ij,...i->...j", relative, translation).abs() - box_half_size \
        - torch.einsum("...ij,...i->...j", absolute, half_size)
    one, two = [1, 2, 0], [2, 0, 1]
    row_one, row_two = relative[..., one, :], relative[..., two, :]
    projected = (translation[..., two, None] * row_one - translation[..., one, None] * row_two).abs()
    first_radius = half_size[..., one, None] * row_two.abs() + half_size[..., two, None] * row_one.abs()
    second_radius = box_half_size[..., None, one] * absolute[..., two] + box_half_size[..., None, two] * absolute[..., one]
    sq = row_one ** 2 + row_two ** 2
    usable = sq > parallel_axis_epsilon ** 2
    length = torch.where(usable, sq, torch.ones_like(sq)).sqrt()
    cross = torch.where(usable, (projected - first_radius - second_radius) / length, torch.full_like(length, -1e9))
    return torch.maximum(torch.maximum(first.amax(-1), second.amax(-1)), cross.amax((-2, -1)))


def box_box_sat_axes(center, rotation, half_size, box_center, box_rotation, box_half_size, *, parallel_axis_epsilon=1e-7):
    """The three parts of box_box_sat: (max over the first box's face normals, over the second box's face normals, over
    the 9 edge-edge cross axes). box_box_sat = their maximum; used to report which kind of axis separates."""
    relative = torch.einsum("...ji,...jk->...ik", rotation, box_rotation)
    translation = torch.einsum("...ji,...j->...i", rotation, box_center - center)
    absolute = relative.abs()
    first = translation.abs() - half_size - torch.einsum("...ij,...j->...i", absolute, box_half_size)
    second = torch.einsum("...ij,...i->...j", relative, translation).abs() - box_half_size \
        - torch.einsum("...ij,...i->...j", absolute, half_size)
    one, two = [1, 2, 0], [2, 0, 1]
    row_one, row_two = relative[..., one, :], relative[..., two, :]
    projected = (translation[..., two, None] * row_one - translation[..., one, None] * row_two).abs()
    first_radius = half_size[..., one, None] * row_two.abs() + half_size[..., two, None] * row_one.abs()
    second_radius = box_half_size[..., None, one] * absolute[..., two] + box_half_size[..., None, two] * absolute[..., one]
    sq = row_one ** 2 + row_two ** 2
    usable = sq > parallel_axis_epsilon ** 2
    length = torch.where(usable, sq, torch.ones_like(sq)).sqrt()
    cross = torch.where(usable, (projected - first_radius - second_radius) / length, torch.full_like(length, -1e9))
    return first.amax(-1), second.amax(-1), cross.amax((-2, -1))


def box_box_exact_sampled(c1, R1, h1, c2, R2, h2, n=40):
    """Reference distance between separated boxes by dense surface sampling (n x n points per face of each box, the
    minimum of the other box's exact SDF over them, both directions); an upper bound converging to the exact distance.
    Inputs [P, ...]; returns [P]."""
    g = torch.linspace(-1, 1, n)
    a, b = torch.meshgrid(g, g, indexing="ij")
    a, b = a.reshape(-1), b.reshape(-1); o = torch.ones_like(a)
    faces = torch.cat([torch.stack([s * o, a, b], -1) for s in (1., -1.)] + [torch.stack([a, s * o, b], -1) for s in (1., -1.)]
                      + [torch.stack([a, b, s * o], -1) for s in (1., -1.)])          # [6 n^2, 3] in [-1, 1]^3

    def one_way(cA, RA, hA, cB, RB, hB):
        pts = torch.einsum("pij,pkj->pki", RA, faces[None] * hA[:, None]) + cA[:, None]  # surface of A, world
        u = torch.einsum("pji,pkj->pki", RB, pts - cB[:, None])
        return box_sdf_local(u, hB[:, None]).amin(-1)
    return torch.minimum(one_way(c1, R1, h1, c2, R2, h2), one_way(c2, R2, h2, c1, R1, h1))


def body_box_signed(cb, Rb, hb, c, R, h):
    return box_box_sat(cb, Rb, hb, c, R, h)


class Prims:
    """Primitive poses of a set of (frame, primitive) pairs, split by type, for clearance evaluation against boxes.
    Built from ExactGeometry.primitives world dicts. `index` maps each type's rows back to (frame, shape)."""

    def __init__(self, geom, world, frames=None, shapes=None, mask=None):
        """world: dict centers [F, S, 3], rotations [F, S, 3, 3], endpoints [F, S, 2, 3] (torch). Select pairs by
        frames x shapes, or by a boolean mask [F, S]."""
        comp = geom.compiled
        F, S = world["centers"].shape[:2]
        if mask is None:
            m = torch.zeros(F, S, dtype=torch.bool)
            fr = torch.arange(F) if frames is None else torch.as_tensor(frames)
            sh = torch.arange(S) if shapes is None else torch.as_tensor(shapes)
            m[fr[:, None], sh[None, :]] = True
        else:
            m = torch.as_tensor(mask, dtype=torch.bool)
        self.F, self.S = F, S
        self.mask = m
        kinds = comp["indices"]
        rad = comp["radii"].float(); half = comp["half_sizes"].float()
        self.parts = {}
        for kind in ("sphere", "capsule", "box"):
            ids = kinds[kind]
            if not len(ids):
                continue
            sel = torch.zeros(S, dtype=torch.bool); sel[ids] = True
            mm = m & sel[None]
            f, s = torch.nonzero(mm, as_tuple=True)
            if not len(f):
                continue
            d = dict(f=f, s=s)
            if kind == "sphere":
                d["p"] = world["centers"][f, s]; d["r"] = rad[s]
            elif kind == "capsule":
                d["e0"] = world["endpoints"][f, s, 0]; d["e1"] = world["endpoints"][f, s, 1]; d["r"] = rad[s]
            else:
                d["c"] = world["centers"][f, s]; d["R"] = world["rotations"][f, s]; d["h"] = half[s]
            self.parts[kind] = d

    def n(self):
        return sum(len(d["f"]) for d in self.parts.values())

    def pairs(self):
        """(f, s) of all rows in the concatenated order of `clearance`."""
        fs = [d["f"] for d in self.parts.values()]; ss = [d["s"] for d in self.parts.values()]
        return torch.cat(fs), torch.cat(ss)

    def clearance(self, c, R, h):
        """[N, K] signed clearance of every selected (frame, primitive) pair to K boxes (c [K, 3], R [K, 3, 3], h [K, 3]).
        Row order: spheres, capsules, boxes (see pairs())."""
        out = []
        for kind, d in self.parts.items():
            if kind == "sphere":
                out.append(sphere_signed(d["p"][:, None], d["r"][:, None], c[None], R[None], h[None]))
            elif kind == "capsule":
                out.append(capsule_signed(d["e0"][:, None], d["e1"][:, None], d["r"][:, None], c[None], R[None], h[None]))
            else:
                n, K = len(d["f"]), len(c)
                out.append(body_box_signed(d["c"][:, None].expand(n, K, 3), d["R"][:, None].expand(n, K, 3, 3),
                                           d["h"][:, None].expand(n, K, 3), c[None].expand(n, K, 3),
                                           R[None].expand(n, K, 3, 3), h[None].expand(n, K, 3)))
        return torch.cat(out, 0) if out else torch.zeros(0, len(c))

    def bound_centers(self):
        """[N, 3] centre and [N] bounding radius of every row (for range culling)."""
        cs, rs = [], []
        for kind, d in self.parts.items():
            if kind == "sphere":
                cs.append(d["p"]); rs.append(d["r"])
            elif kind == "capsule":
                cs.append(0.5 * (d["e0"] + d["e1"])); rs.append(0.5 * (d["e1"] - d["e0"]).norm(dim=-1) + d["r"])
            else:
                cs.append(d["c"]); rs.append(d["h"].norm(dim=-1))
        return torch.cat(cs), torch.cat(rs)


def boxes_from_params(c, h, psi):
    return c, rotz_t(psi), h
