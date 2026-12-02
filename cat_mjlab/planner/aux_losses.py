"""Kinematic auxiliary losses for the flow planner (docs/cos_natural_motion.md, S3; Neon's fix review, D/B2).

All terms act on the denoised estimate x1_hat = x_t + (1 - t) v of the training chunk, are weighted by t^2 (x1_hat is only
meaningful near the data end of the flow) and are scaled to be O(0.1-1) at typical violations:

  vel0    velocity continuity at t = 0: the first planned frame (0.1 s) vs the start pose advanced by the measured state
          velocity, as a hinge beyond the data chunk's own deviation from that extrapolation (chunk features: pelvis x, y, z from the chunk-frame linear velocity, heading / roll / pitch from the
          angular velocity, joints from the joint velocities), in units of the chunk normalizer's frame-0 std
  deriv   derivative matching with the start prepended: first and second differences of x1_hat vs the data chunk
          (normalized per feature); suppresses frame-to-frame jitter without biasing toward slower plans
  skate   pivot-aware foot skating: per foot, soft minimum over its low cover spheres (bottom within ~2 cm of the chunk's
          stance level) of the horizontal displacement (cm per 0.1 s), squared, weighted by the foot's contact
  self    self-penetration of the 35-primitive proxy beyond the neutral-walking calibration (non-adjacent pairs,
          cat_mjlab/cos/selfcol.py), cm squared
  clear   obstacle clearance hinge on the 497-sphere cover in the local grid: relu(margin - clearance) in cm squared, only on
          examples whose data chunk is itself clear by >= margin (so the loss never fights the data)
"""
from __future__ import annotations

import torch


from .data import chunk_qpos
from .grid import sample_local_grid

DEFAULT_WEIGHTS = dict(vel0=0.5, deriv=0.2, skate=0.02, self=0.2, clear=0.05)


def start_features(state):
    """Start pose [B, 35] (chunk frame: pelvis at the origin, heading 0) and its rate [B, 35] (per s) from state [B, 67]."""
    z = torch.zeros_like(state[:, :1])
    pose = torch.cat((z, z, state[:, 58:59], z, state[:, 59:60], state[:, 60:61], state[:, :29]), -1)
    rate = torch.cat((state[:, 61:64], state[:, 66:67], state[:, 64:65], state[:, 65:66], state[:, 29:58]), -1)
    return pose, rate


class AuxLosses:
    def __init__(self, mj_model, norm, device, weights=None, margin=0.02, calib=None):
        from cat_mjlab.cos.selfcol import TOL, SelfCollision
        from cat_mjlab.exact_geometry import ExactGeometry

        from .fk import BodySpheres
        self.norm, self.device, self.margin = norm, device, float(margin)
        self.w = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.spheres = BodySpheres(mj_model, device)
        names = [mj_model.body(i).name for i in range(mj_model.nbody)]
        feet = [names.index("left_ankle_roll_link"), names.index("right_ankle_roll_link")]
        self.foot_mask = [(self.spheres.bodies == f) for f in feet]
        self.sc = None
        if self.w.get("self", 0) > 0:
            G = ExactGeometry(device, model=mj_model)
            self.sc = SelfCollision(G, calib=calib)
            self.sc_off = (self.sc.tol - TOL).clamp_min(0)          # calibrated slack per pair (m)
            self.sc.pairs_t = torch.as_tensor(self.sc.pairs, device=device, dtype=torch.long)

    def __call__(self, x1_hat_n, x1_n, t, state, grid):
        """x1_hat_n, x1_n: normalized chunks [B, H, 35]; t [B]; state raw [B, 67]; grid uint8 [B, ...]. -> (total, parts)."""
        nm = self.norm
        x = nm.denorm("chunk", x1_hat_n.float()); y = nm.denorm("chunk", x1_n.float())
        wt = t.float() ** 2
        std0 = nm.chunk_std[0]
        parts = {}
        pose0, rate0 = start_features(state.float())
        if self.w.get("vel0", 0) > 0:
            pred = pose0 + 0.1 * rate0           # hinge: no penalty up to the data's own constant-velocity error
            parts["vel0"] = (torch.relu((x[:, 0] - pred).abs() - (y[:, 0] - pred).abs()) / std0).pow(2).mean(-1)
        if self.w.get("deriv", 0) > 0:
            sx = torch.cat((pose0[:, None], x), 1); sy = torch.cat((pose0[:, None], y), 1)
            d1 = (sx[:, 1:] - sx[:, :-1]) - (sy[:, 1:] - sy[:, :-1])
            d2 = (sx[:, 2:] - 2 * sx[:, 1:-1] + sx[:, :-2]) - (sy[:, 2:] - 2 * sy[:, 1:-1] + sy[:, :-2])
            parts["deriv"] = ((d1 / std0) ** 2).mean((-1, -2)) + ((d2 / std0) ** 2).mean((-1, -2))
        need_fk = any(self.w.get(k, 0) > 0 for k in ("skate", "clear"))
        b, h, _ = x.shape
        q = chunk_qpos(x)                                              # [B, H, 36]
        if need_fk:
            cen = self.spheres(q)                                      # [B, H, S, 3]
            r = self.spheres.radii
            if self.w.get("skate", 0) > 0:
                # pivot-aware planted-foot skating: per foot and frame pair, the soft minimum (tau 0.5 cm) of the horizontal
                # displacement over its spheres that are low (bottom within ~2 cm of the chunk's stance level = lowest foot
                # sphere bottom over the chunk), weighted by the foot's contact; a rolling foot keeps one point still
                base = torch.stack([(cen[:, :, m][..., 2] - r[m]).amin(-1) for m in self.foot_mask], -1).amin((-1, -2))  # [B]
                sk = 0
                for m in self.foot_mask:
                    c = cen[:, :, m]
                    hb = (c[..., 2] - r[m]) - base[:, None, None]                        # [B, H, s] stance-relative
                    hm = torch.maximum(hb[:, 1:], hb[:, :-1])
                    w = torch.sigmoid((0.02 - hm) / 0.004)                               # [B, H-1, s]
                    d = ((c[:, 1:, :, :2] - c[:, :-1, :, :2]).pow(2).sum(-1) + 1e-10).sqrt() / 0.01      # cm per 0.1 s
                    pw = w / w.sum(-1, keepdim=True).clamp_min(1e-6)                     # weights of the low spheres
                    soft = -0.5 * torch.log((pw * torch.exp(-d / 0.5)).sum(-1).clamp_min(1e-30))   # weighted soft min
                    contact = w.amax(-1)
                    sk = sk + (contact * soft.clamp_min(0) ** 2).mean(-1)
                parts["skate"] = sk
            if self.w.get("clear", 0) > 0:
                sdf = sample_local_grid(grid, cen.reshape(b, -1, 3)).reshape(b, h, -1)
                clr = sdf - r
                with torch.no_grad():
                    cy = sample_local_grid(grid, self.spheres(chunk_qpos(y)).reshape(b, -1, 3)).reshape(b, h, -1) - r
                    ok = (cy.amin((-1, -2)) >= self.margin).float()
                parts["clear"] = ok * ((torch.relu(self.margin - clr) / 0.01) ** 2).sum(-1).mean(-1)
        total, out = 0, {}
        if self.sc is not None:
            # 1) penetrating pairs without grad; 2) their separations on detached world primitives, so the backward of
            # the box distances of other pairs (non-finite at degenerate configurations) never reaches the FK; non-finite
            # entries of the primitive gradients are zeroed and the result is chained into the FK linearly
            qf = q.reshape(-1, q.shape[-1])
            with torch.no_grad():
                pen = (-self.sc.pair_separation(qf) - self.sc_off[None] > 0).any(0)
            lv = torch.zeros((), device=q.device)
            if pen.any():
                W, _ = self.sc.G.primitives(qf)
                keys = ("centers", "rotations", "endpoints")
                Wd = dict(W); Wd.update({k: W[k].detach().requires_grad_(True) for k in keys})
                with torch.enable_grad():
                    sep = self.sc.separation_world(Wd, self.sc.pairs_t[pen])
                    dep = torch.relu(-sep - self.sc_off[pen][None])
                    lv = (wt * ((dep / 0.01) ** 2).sum(-1).reshape(b, h).mean(-1)).mean()
                    gs = torch.autograd.grad(lv, [Wd[k] for k in keys], allow_unused=True)
                sur = sum((W[k] * torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)).sum()
                          for k, g in zip(keys, gs) if g is not None)
                total = total + self.w["self"] * (sur - sur.detach() + lv.detach())
            out["self"] = float(lv)
        for k, v in parts.items():
            lv = (wt * v).mean()
            total = total + self.w[k] * lv
            out[k] = float(lv.detach())
        return total, out
