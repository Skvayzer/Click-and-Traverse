"""Voxel grids and swept-body distance fields used by spec C (significance statistic) and spec G (V_delta, Stage 1).

Grid(h): voxel centres origin + (i + 1/2) h. Sweeper.sdf: band-limited min over (frame, primitive) pairs of the exact
point-to-primitive signed distance from each voxel centre (capsules: point-segment distance - r; spheres; boxes: the box
SDF) - the swept body's signed distance field. Sweeper.frame_max: for each frame, the max of a voxel field over the
voxels whose centres lie inside the selected primitives at that frame (inside_t of review Fix 3.1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

ZMAX = 2.10


@dataclass
class Grid:
    origin: np.ndarray
    shape: tuple
    h: float

    @property
    def n(self):
        return int(np.prod(self.shape))

    def centers(self):
        ix, iy, iz = np.meshgrid(*[np.arange(s) for s in self.shape], indexing="ij")
        return self.origin + (np.stack([ix, iy, iz], -1).reshape(-1, 3) + 0.5) * self.h

    def center_of(self, flat):
        i = np.stack(np.unravel_index(np.asarray(flat), self.shape), -1)
        return self.origin + (i + 0.5) * self.h

    def index(self, ijk):
        return np.ravel_multi_index(tuple(np.asarray(ijk).T), self.shape)


def make_grid(lo, hi, h, pad=0.45, zmax=ZMAX):
    x0 = math.floor((lo[0] - pad) / h) * h; y0 = math.floor((lo[1] - pad) / h) * h
    nx = int(math.ceil((hi[0] + pad - x0) / h)); ny = int(math.ceil((hi[1] + pad - y0) / h))
    return Grid(np.array([x0, y0, 0.]), (nx, ny, int(round(zmax / h))), h)


class Sweeper:
    def __init__(self, geom):
        self.g = geom
        c = geom.compiled
        self.kind = {}
        for k, idx in c["indices"].items():
            for s in idx.tolist():
                self.kind[s] = k
        self.radii = c["radii"].float(); self.half = c["half_sizes"].float()
        loc = c["local_endpoints"]
        self.reach = []
        for s in range(geom.n_shapes):
            k = self.kind[s]
            self.reach.append(float(self.half[s].norm()) if k == "box" else
                              float((loc[s, 1] - loc[s, 0]).norm() / 2 + self.radii[s]) if k == "capsule" else
                              float(self.radii[s]))
        self._st = {}

    def world(self, q):
        return self.g.primitives(torch.as_tensor(np.asarray(q), dtype=torch.float32))[0]

    def stencil(self, r, h):
        k = int(math.ceil(r / h)) + 1
        key = (k, h)
        if key not in self._st:
            o = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
            o = o[np.linalg.norm(o, axis=1) * h <= r + h]
            self._st[key] = torch.as_tensor(o, dtype=torch.long)
        return self._st[key]

    def _pairs(self, world, frames, mask):
        F = world["centers"].shape[0]
        fr = torch.arange(F) if frames is None else torch.as_tensor(frames)
        for s in range(self.g.n_shapes):
            fs = fr if mask is None else fr[torch.as_tensor(mask)[fr, s]]
            if len(fs):
                yield s, fs

    def _dist(self, s, world, f, grid, reach_extra, chunk=64):
        """Yields (frames f_chunk [n], flat voxel idx [n, K], ok [n, K], dist [n, K]) for primitive s."""
        h = grid.h
        st = self.stencil(self.reach[s] + reach_extra, h)
        org = torch.as_tensor(grid.origin, dtype=torch.float32)
        shp = torch.as_tensor(grid.shape)
        mul = torch.tensor([grid.shape[1] * grid.shape[2], grid.shape[2], 1])
        cen, rot, end = world["centers"], world["rotations"], world["endpoints"]
        for a in range(0, len(f), chunk):
            ff = f[a:a + chunk]
            c = cen[ff, s]
            base = torch.floor((c - org) / h).long()
            idx = base[:, None, :] + st[None]
            ok = ((idx >= 0) & (idx < shp)).all(-1)
            p = org + (idx.float() + 0.5) * h
            k = self.kind[s]
            if k == "capsule":
                e0, e1 = end[ff, s, 0][:, None], end[ff, s, 1][:, None]
                d = e1 - e0
                t = (((p - e0) * d).sum(-1) / (d * d).sum(-1).clamp_min(1e-9)).clamp(0, 1)
                dist = (p - (e0 + t[..., None] * d)).norm(dim=-1) - self.radii[s]
            elif k == "sphere":
                dist = (p - c[:, None]).norm(dim=-1) - self.radii[s]
            else:
                u = torch.einsum("nji,nkj->nki", rot[ff, s], p - c[:, None])
                o = u.abs() - self.half[s]
                dist = o.clamp_min(0).norm(dim=-1) + o.amax(-1).clamp_max(0)
            # clamp to [0, shape - 1] on every axis: out-of-grid stencil entries (ok = False) must still index inside the
            # field, because frame_max reads fld[flat] before masking with ok (review fix 9; e.g. z >= ZMAX)
            flat = (torch.minimum(idx.clamp_min(0), shp - 1) * mul).sum(-1)
            yield ff, flat, ok, dist

    def sdf(self, grid, world, frames=None, mask=None, band=0.6):
        """[grid.n] band-limited min signed distance of voxel centres to the swept selected primitives."""
        out = torch.full((grid.n,), band)
        for s, fs in self._pairs(world, frames, mask):
            for ff, flat, ok, dist in self._dist(s, world, fs, grid, band):
                out.scatter_reduce_(0, flat[ok], dist[ok], reduce="amin")
        return out.clamp(max=band).numpy()

    def frame_max(self, grid, world, mask, field, inside=0.0):
        """[F] per frame: max of field[v] over voxels v whose centres are inside (dist <= inside) a selected primitive;
        0 at frames with no inside voxel."""
        F = world["centers"].shape[0]
        out = torch.zeros(F)
        fld = torch.as_tensor(field, dtype=torch.float32)
        for s, fs in self._pairs(world, None, mask):
            for ff, flat, ok, dist in self._dist(s, world, fs, grid, 0.0):
                sel = ok & (dist <= inside)
                val = torch.where(sel, fld[flat], torch.full_like(dist, -1e9)).amax(1)
                out.scatter_reduce_(0, ff, val.clamp_min(0), reduce="amax")
        return out.numpy()

    def occupancy(self, grid, world, frames=None, mask=None, within=0.0):
        """[grid.n] bool: voxel centre within `within` of a selected primitive at some selected frame."""
        out = torch.zeros(grid.n, dtype=torch.bool)
        for s, fs in self._pairs(world, frames, mask):
            for ff, flat, ok, dist in self._dist(s, world, fs, grid, max(within, 0.)):
                sel = ok & (dist <= within)
                out[flat[sel]] = True
        return out.numpy()


class BodySDF:
    """Exact signed distance of arbitrary points to the swept proxy body (all selected frames), chunked."""

    def __init__(self, geom, world, frames=None):
        c = geom.compiled
        F = world["centers"].shape[0]
        fr = torch.arange(F) if frames is None else torch.as_tensor(frames)
        idx = c["indices"]
        self.sph = (world["centers"][fr][:, idx["sphere"]].reshape(-1, 3), c["radii"][idx["sphere"]].float().repeat(len(fr)))
        e = world["endpoints"][fr][:, idx["capsule"]]
        self.cap = (e[:, :, 0].reshape(-1, 3), e[:, :, 1].reshape(-1, 3), c["radii"][idx["capsule"]].float().repeat(len(fr)))
        self.box = (world["centers"][fr][:, idx["box"]].reshape(-1, 3), world["rotations"][fr][:, idx["box"]].reshape(-1, 3, 3),
                    c["half_sizes"][idx["box"]].float().repeat(len(fr), 1))

    def __call__(self, points, chunk=512):
        P = torch.as_tensor(points, dtype=torch.float32)
        out = []
        for a in range(0, len(P), chunk):
            p = P[a:a + chunk][:, None]
            d = []
            c, r = self.sph
            if len(c):
                d.append(((p - c[None]).norm(dim=-1) - r[None]).amin(1))
            e0, e1, r = self.cap
            if len(e0):
                dd = e1 - e0
                t = (((p - e0[None]) * dd[None]).sum(-1) / (dd * dd).sum(-1).clamp_min(1e-9)[None]).clamp(0, 1)
                d.append(((p - (e0[None] + t[..., None] * dd[None])).norm(dim=-1) - r[None]).amin(1))
            c, R, h = self.box
            if len(c):
                u = torch.einsum("bji,pbj->pbi", R, p - c[None])
                o = u.abs() - h[None]
                d.append((o.clamp_min(0).norm(dim=-1) + o.amax(-1).clamp_max(0)).amin(1))
            out.append(torch.stack(d, 0).amin(0))
        return torch.cat(out).numpy() if out else np.zeros(0)
