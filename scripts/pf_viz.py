#!/usr/bin/env python3
"""Figures of PF-inverse placement vs old COS (docs/cos_pf_inverse.md): per-scene field figure, "how it's made" panels.

Helpers are imported by scripts/pf_video.py and scripts/pf_html.py.

  python scripts/pf_viz.py --results RUN/results.jsonl --windows w1,w2,... --set SET.jsonl --out FIGDIR [--howto w]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
NAT = Path.home() / "nat_data"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.lines import Line2D

# colours: region identity = categorical slots in fixed order; field = one sequential hue; boxes neutral / red
REG_COL = dict(upright="#257de0", arm_L="#f47230", arm_R="#00b894", feet="#f2a600", yaw="#ee7fac", lateral="#6a4ce2",
               D="#8a8a8a", blend50="#a8a8a8", blend75="#c2c2c2")
REG_NAME = dict(upright="(a) head/trunk up", arm_L="(b) left arm down", arm_R="(c) right arm down", yaw="(d) torso un-rotated",
                feet="(e) foot lowered", lateral="(f) bulge removed", D="D(M) upright chord walk", blend50="blend 0.5",
                blend75="blend 0.75")
OLD_COL = "#ec4647"
NEW_COL = "#191919"
M_COL = "#d9d9d9"
TXT2 = "#666666"
FIELD_CMAP = "Greens"
PUSH_COL = "#006d2c"
DEV_COL = "#191919"


def seed_of(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


_G = _SW = _BANK = None


def env():
    global _G, _SW, _BANK
    if _G is None:
        import torch
        torch.set_num_threads(4)
        from cat_mjlab.exact_geometry import ExactGeometry
        from cat_mjlab.cos import pf_inverse as pf
        _G = ExactGeometry(); _SW = pf.Sweeper(_G)
        _BANK = pickle.load(open(NAT / "gait_bank_v1.pkl", "rb"))
    return _G, _SW, _BANK


def rerun(w, hp=None):
    """Re-run PF on one window record (deterministic: same seed as scripts/pf_run.py)."""
    from cat_mjlab.cos import pf_inverse as pf
    G, SW, BANK = env()
    M = np.load(w["npz"])["M"].astype(np.float64)
    H = dict(pf.HP); H.update(hp or {})
    return pf.generate(G, SW, M, BANK, np.random.default_rng(seed_of(w["window"])), H)


# ------------------------------------------------------------------------------------------------------------ geometry
def box_poly(b, view):
    """Top view: rotated footprint polygon; side view (x-z): rectangle of the rotated footprint's x-extent."""
    c, h, yaw = np.asarray(b["center"]), np.asarray(b["half"]), b.get("yaw", 0.)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    corners = (R @ (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * h[:2]).T).T + c[:2]
    if view == "top":
        return corners
    x0, x1 = corners[:, 0].min(), corners[:, 0].max()
    return np.array([[x0, c[2] - h[2]], [x1, c[2] - h[2]], [x1, c[2] + h[2]], [x0, c[2] + h[2]]])


def draw_boxes(ax, boxes, view, color, ls="-", lw=1.6, fill_alpha=0.10, label=None, only=("main", "support")):
    first = True
    for b in boxes:
        if b.get("role") not in only:
            continue
        p = box_poly(b, view)
        ax.add_patch(Polygon(p, closed=True, fc=color, alpha=fill_alpha, ec="none", zorder=4))
        ax.add_patch(Polygon(p, closed=True, fill=False, ec=color, ls=ls, lw=lw if b.get("role") == "main" else lw * 0.6,
                             zorder=6, label=label if first else None))
        first = False


def proj(grid, flat, view):
    """Max projection of a voxel subset: top (x, y) or side (x, z) boolean image, transposed for imshow (origin lower)."""
    img = np.zeros(grid.n, bool); img[flat] = True
    img = img.reshape(grid.shape)
    im = img.any(2) if view == "top" else img.any(1)
    return im.T


def extent(grid, view):
    x0, y0 = grid.origin[:2]; nx, ny, nz = grid.shape; h = grid.h
    return [x0, x0 + nx * h, y0, y0 + ny * h] if view == "top" else [x0, x0 + nx * h, 0, nz * h]


def overlay(ax, grid, flat, view, color, alpha=0.55, z=2):
    if flat is None or not len(flat):
        return
    im = proj(grid, flat, view)
    rgba = np.zeros(im.shape + (4,))
    rgba[..., :3] = matplotlib.colors.to_rgb(color); rgba[..., 3] = im * alpha
    ax.imshow(rgba, origin="lower", extent=extent(grid, view), interpolation="nearest", zorder=z)


def field_slice(r, view, at, res=0.025, rho=0.30):
    from cat_mjlab.cos.pf_inverse import field_value
    ctx = r["ctx"]; s1 = r["s1"]; grid = ctx.grid
    ex = extent(grid, view)
    xs = np.arange(ex[0], ex[1], res); ys = np.arange(ex[2], ex[3], res)
    X, Y = np.meshgrid(xs, ys)
    if view == "top":
        P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, at)], -1)
    else:
        P = np.stack([X.ravel(), np.full(X.size, at), Y.ravel()], -1)
    act = s1["w"] > 1e-6
    val, _ = field_value(P, grid.center_of(s1["C"][act]), s1["w"][act], rho)
    return X, Y, val.reshape(X.shape)


def sig_regional(ctx):
    return [q for q in ctx.sig if q["kind"] == "regional"]


def arrows(G, r, n_frames=3, max_per=6):
    """(points [P,3], push [P,3], deviation [P,3]) on M's deviating primitives at a few frames of the largest regional
    relaxation; push = -grad Phi of the stage-1 voxel field (falls back to the box field)."""
    import torch
    from cat_mjlab.cos.pf_inverse import field_value, box_field
    ctx = r["ctx"]; s1 = r["s1"]
    reg = sig_regional(ctx) or ctx.sig
    if not reg:
        return None
    q = max(reg, key=lambda x: x["e"])
    wM, _ = G.primitives(torch.as_tensor(ctx.M, dtype=torch.float32))
    cM, cq = wM["centers"].numpy(), q["world"]["centers"].numpy()
    mask = q["dev_mask"]
    score = mask.sum(1)
    if score.max() == 0:
        return None
    disp = np.linalg.norm(cM - cq, axis=-1) * mask
    t_best = np.argsort(-disp.max(1))
    frames = []
    for t in t_best:
        if all(abs(t - f) > 20 for f in frames):
            frames.append(int(t))
        if len(frames) >= n_frames:
            break
    P, PU, DV = [], [], []
    for t in frames:
        ss = np.argsort(-disp[t])[:max_per]
        ss = [s for s in ss if mask[t, s]]
        for s in ss:
            P.append(cM[t, s]); DV.append(cM[t, s] - cq[t, s])
    P = np.array(P); DV = np.array(DV)
    if s1 is not None:
        act = s1["w"] > 1e-6
        _, PU = field_value(P, ctx.grid.center_of(s1["C"][act]), s1["w"][act])
    else:
        PU = np.zeros_like(P)
    return dict(points=P, push=PU, dev=DV, region=q["region"], frames=frames)


def draw_arrows(ax, A, view, scale=0.25):
    if A is None or not len(A["points"]):
        return
    i, j = (0, 1) if view == "top" else (0, 2)
    P = A["points"]
    for vec, col, lab in ((A["dev"], DEV_COL, "M - q (actual deviation)"), (A["push"], PUSH_COL, "-grad Phi (field push)")):
        n = np.linalg.norm(vec[:, [i, j]], axis=1)
        ok = n > 1e-9
        if not ok.any():
            continue
        u = vec[ok][:, [i, j]] / n[ok, None] * scale
        ax.quiver(P[ok, i], P[ok, j], u[:, 0], u[:, 1], angles="xy", scale_units="xy", scale=1, color=col, width=0.004,
                  headwidth=4, zorder=8, label=lab)


def m_sweep(ctx, view, ax):
    overlay(ax, ctx.grid, np.where(ctx.dM <= 0)[0], view, "#9e9e9e", alpha=0.45, z=1)


def paths(ax, ctx, view):
    i, j = (0, 1) if view == "top" else (0, 2)
    M = ctx.M; D = ctx.Ds[ctx.k_star]
    if view == "top":
        ax.plot(M[:, 0], M[:, 1], color="#4d4d4d", lw=1.4, zorder=7, label="M pelvis path")
        ax.plot(D[:, 0], D[:, 1], color="#4d4d4d", lw=1.2, ls="--", zorder=7, label="D(M) pelvis path")
    else:
        ax.plot(M[:, 0], M[:, 2], color="#4d4d4d", lw=1.4, zorder=7)
        ax.plot(D[:, 0], D[:, 2], color="#4d4d4d", lw=1.2, ls="--", zorder=7)


def view_limits(ax, ctx, boxes_list, view):
    pts = [ctx.M[:, :2]]
    for bs in boxes_list:
        for b in bs:
            if b.get("role") in ("main", "support"):
                pts.append(box_poly(b, "top"))
    P = np.concatenate(pts)
    x0, x1 = P[:, 0].min() - 0.5, P[:, 0].max() + 0.5
    if view == "top":
        y0, y1 = P[:, 1].min() - 0.6, P[:, 1].max() + 0.6
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    else:
        ax.set_xlim(x0, x1); ax.set_ylim(0, 2.0)
    ax.set_aspect("equal")


def style(ax, title, view):
    ax.set_title(title, fontsize=10, loc="left", color="#191919")
    ax.set_xlabel("x along chord (m)", fontsize=8, color=TXT2)
    ax.set_ylabel("y (m)" if view == "top" else "z (m)", fontsize=8, color=TXT2)
    ax.tick_params(labelsize=7, colors=TXT2)
    for s in ax.spines.values():
        s.set_color("#cccccc")


# --------------------------------------------------------------------------------------------------- scene figure
def block_table(ax, rec):
    """Per-region block marks for old (best of its scenes) and new."""
    ax.axis("off")
    sig = [c for c in rec["cf"] if c["sig"]]
    rows = []
    newb = (rec.get("pf") or {}).get("block", {})
    olds = rec.get("old") or []
    for c in sig:
        nb = newb.get(c["name"], {}).get("blocked")
        ob = None
        if olds:
            ob = sum(bool(o.get("block", {}).get(c["name"], {}).get("blocked")) for o in olds)
        rows.append((REG_NAME.get(c["region"], c["region"]) + ("" if c["kind"] == "regional" else ""),
                     f"{c['dev']:.2f}", "-" if ob is None else f"{ob}/{len(olds)}", "-" if nb is None else ("yes" if nb else "no")))
    if not rows:
        ax.text(0, 0.95, "no significant counterfactual\n(straight / style-only motion)", fontsize=9, va="top")
        return
    ax.text(0, 1.0, "Does relaxing the manoeuvre hit a box?", fontsize=9, va="top", weight="bold")
    ax.text(0, 0.93, f"{'counterfactual':26s}{'dev m':>7s}{'old':>7s}{'new':>6s}", fontsize=7.5, va="top", family="monospace")
    for k, (a, b, c, d) in enumerate(rows[:13]):
        ax.text(0, 0.87 - k * 0.058, f"{a[:26]:26s}{b:>7s}{c:>7s}{d:>6s}", fontsize=7.5, va="top", family="monospace",
                color="#191919")


def scene_figure(rec, r, old_scene, path, title):
    G, _, _ = env()
    ctx = r["ctx"]
    new_boxes = r["boxes"]
    old_boxes = old_scene["boxes"] if old_scene else []
    fig = plt.figure(figsize=(17, 9.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.55], hspace=0.28, wspace=0.18)
    A = arrows(G, r) if r["s1"] is not None else None
    act = None
    if r["s1"] is not None:
        act = r["s1"]["w"] > 1e-6
        P = ctx.grid.center_of(r["s1"]["C"][act]); W = r["s1"]["w"][act]
        zc = float((P[:, 2] * W).sum() / W.sum()); yc = float((P[:, 1] * W).sum() / W.sum())
    for row, view in enumerate(("top", "side")):
        # OLD
        ax = fig.add_subplot(gs[row, 0])
        m_sweep(ctx, view, ax); paths(ax, ctx, view)
        draw_boxes(ax, old_boxes, view, OLD_COL, ls="--", label="old COS boxes")
        if old_scene:
            draw_boxes(ax, old_boxes, view, "#bbbbbb", ls=":", lw=0.8, fill_alpha=0.0, only=("distractor",))
        view_limits(ax, ctx, [old_boxes, new_boxes], view)
        style(ax, f"OLD (COS rules) - {'top' if view == 'top' else 'side'} view", view)
        # NEW
        ax = fig.add_subplot(gs[row, 1])
        m_sweep(ctx, view, ax)
        for q in ctx.sig:
            overlay(ax, ctx.grid, q["B"], view, REG_COL.get(q["region"], "#888888"), alpha=0.35, z=2)
        if r["s1"] is not None:
            X, Y, V = field_slice(r, view, zc if view == "top" else yc)
            if V.max() > 0:
                ax.contourf(X, Y, V, levels=np.linspace(V.max() * 0.02, V.max(), 8), cmap=FIELD_CMAP, alpha=0.55, zorder=3)
                ax.contour(X, Y, V, levels=np.linspace(V.max() * 0.02, V.max(), 8), colors=PUSH_COL, linewidths=0.4,
                           zorder=3)
            i, j = (0, 1) if view == "top" else (0, 2)
            ax.scatter(P[:, i], P[:, j], s=10 + 60 * W / W.max(), c=PUSH_COL, marker="s", zorder=5, label="field sources")
        paths(ax, ctx, view)
        draw_boxes(ax, new_boxes, view, NEW_COL, label="new PF boxes")
        if not new_boxes and r.get("boxes_partial"):          # FAIL: show what was fitted before verification failed
            draw_boxes(ax, r["boxes_partial"], view, "#8a8a8a", ls=":", fill_alpha=0.05, label="partial fit (not verified)")
        draw_arrows(ax, A, view)
        view_limits(ax, ctx, [old_boxes, new_boxes], view)
        zlab = f"Phi slice at {'z' if view == 'top' else 'y'} = {zc if view == 'top' else yc:.2f} m" if r["s1"] is not None else ""
        style(ax, f"NEW (potential field) - {'top' if view == 'top' else 'side'} view. {zlab}", view)
    ax = fig.add_subplot(gs[0, 2]); block_table(ax, rec)
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    hs = [Line2D([], [], color="#9e9e9e", lw=6, alpha=0.6, label="M swept body"),
          Line2D([], [], color="#4d4d4d", lw=1.4, label="M pelvis path"),
          Line2D([], [], color="#4d4d4d", lw=1.2, ls="--", label="D(M) pelvis path (ghost)"),
          Line2D([], [], color=OLD_COL, lw=1.6, ls="--", label="old COS boxes"),
          Line2D([], [], color=NEW_COL, lw=1.6, label="new PF boxes"),
          Line2D([], [], color=PUSH_COL, marker="s", ls="none", label="field sources (voxel weights)"),
          Line2D([], [], color=PUSH_COL, lw=1.5, label="-grad Phi: field push on M"),
          Line2D([], [], color=DEV_COL, lw=1.5, label="M - q: actual deviation")]
    for q in ctx.sig:
        glob = q["kind"] == "global"
        lab = "conflict volume " + ("D(M) / blends (whole body)" if glob else REG_NAME.get(q["region"], q["region"]))
        if not any(h.get_label() == lab for h in hs):
            hs.append(Line2D([], [], color=REG_COL.get("D" if glob else q["region"], "#888"), lw=6, alpha=0.5, label=lab))
    ax.legend(handles=hs, loc="upper left", fontsize=7.5, frameon=False)
    st = rec["status"]
    pfm = rec.get("pf") or {}
    txt = [f"PF status: {st}   unexplained share u = {rec['u']:.2f}   runtime {rec['seconds']:.1f} s",
           f"PF: {pfm.get('n_main', 0)} main boxes, M clearance {pfm.get('m_clear', float('nan')):.3f} m (100 Hz), "
           f"Eq.3 pen (D*) {pfm.get('eq3_pen_Dstar')}"]
    if old_scene:
        om = next((o for o in rec.get("old", []) if o["scene"] == old_scene["scene"]), {})
        txt.append(f"OLD scene {old_scene['scene'][-6:]} ({old_scene['family']}, {','.join(old_scene.get('kinds') or [])}): "
                   f"M clearance {om.get('m_clear', float('nan')):.3f} m")
        if om.get("hand_raised") or pfm.get("hand_raised"):
            txt.append(f"raised hand to box: old {om.get('hand_box', float('nan')):.2f} m, new {pfm.get('hand_box', float('nan')):.2f} m")
    fig.text(0.01, 0.005, "   |   ".join(txt[:2]) + ("\n" + "   |   ".join(txt[2:]) if len(txt) > 2 else ""), fontsize=8.5,
             va="top", color="#191919")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left", weight="bold")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- how-it's-made figure
def howto_figure(rec, r, path, title, view=None):
    G, _, _ = env()
    ctx = r["ctx"]; s1 = r["s1"]
    if view is None:
        reg = sig_regional(ctx)
        vert = any(q["region"] in ("upright", "feet", "arm_L", "arm_R") for q in reg)
        view = "side" if vert else "top"
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.6))
    axs = axs.ravel()
    lims = lambda ax: view_limits(ax, ctx, [r["boxes"]], view)
    # 1 inputs
    ax = axs[0]; m_sweep(ctx, view, ax); paths(ax, ctx, view)
    D = ctx.Ds[ctx.k_star]
    from cat_mjlab.cos.pf_inverse import Sweeper
    _, SW, _ = env()
    dD = SW.sdf(ctx.grid, SW.world(D), np.arange(0, len(D), 2), band=0.02)
    overlay(ax, ctx.grid, np.where(dD <= 0)[0], view, "#4d4d4d", alpha=0.18, z=1)
    lims(ax); style(ax, "1. Input: M (grey sweep) and D(M) (dark ghost, dashed path)", view)
    # 2 counterfactuals
    ax = axs[1]; m_sweep(ctx, view, ax)
    for q in ctx.Q:
        if q["significant"]:
            overlay(ax, ctx.grid, q["dq_inside"], view, REG_COL.get(q["region"], "#888"), alpha=0.35)
    lims(ax); style(ax, "2. Q(M): parts of each significant counterfactual outside M (+5 cm)", view)
    ax.legend(handles=[Line2D([], [], color=REG_COL.get(q["region"], "#888"), lw=6, alpha=0.6,
                              label=f"{REG_NAME.get(q['region'], q['region'])}  dev {q['dev']:.2f} m")
                       for q in ctx.Q if q["significant"] and not q["name"].startswith(("D1", "D2", "D3"))],
              fontsize=6.5, loc="upper right", frameon=False)
    # 3 conflict volume with locality
    ax = axs[2]; m_sweep(ctx, view, ax)
    for q in ctx.sig:
        overlay(ax, ctx.grid, q["B"], view, REG_COL.get(q["region"], "#888"), alpha=0.45)
    lims(ax); style(ax, "3. Conflict volume V_delta: clear of M, within 30 cm of the moved part", view)
    # 4 field
    ax = axs[3]; m_sweep(ctx, view, ax)
    if s1 is not None:
        act = s1["w"] > 1e-6
        P = ctx.grid.center_of(s1["C"][act]); W = s1["w"][act]
        at = float((P[:, 2] * W).sum() / W.sum()) if view == "top" else float((P[:, 1] * W).sum() / W.sum())
        X, Y, V = field_slice(r, view, at)
        if V.max() > 0:
            ax.contourf(X, Y, V, levels=np.linspace(V.max() * 0.02, V.max(), 10), cmap=FIELD_CMAP, alpha=0.7, zorder=3)
        i, j = (0, 1) if view == "top" else (0, 2)
        ax.scatter(P[:, i], P[:, j], s=10 + 80 * W / W.max(), c=PUSH_COL, marker="s", zorder=5)
        draw_arrows(ax, arrows(G, r), view)
    lims(ax); style(ax, "4. Sparse field: voxel sources w >= 0 (min cost, every q blocked), Phi", view)
    # 5 boxes
    ax = axs[4]; m_sweep(ctx, view, ax); paths(ax, ctx, view)
    draw_boxes(ax, r["boxes"], view, NEW_COL)
    lims(ax); style(ax, "5. Boxes: clusters -> grounded / overhead+posts, shrink to clear, grow outward", view)
    # 6 verification
    ax = axs[5]; ax.axis("off")
    pfm = rec.get("pf") or {}
    lines = [f"6. Selection and verification", "",
             f"status: {rec['status']}  (EMPTY if no significant q; REJECT if u > 0.5)",
             f"unexplained-deviation share u = {rec['u']:.2f}",
             f"M clearance at 100 Hz: {pfm.get('m_clear', float('nan')):.3f} m (>= 0.05 required)",
             f"D* penetrates a main box by > 3 cm (Eq. 3): {pfm.get('eq3_pen_Dstar')}",
             f"plausible: supported {pfm.get('supported')}, thickness {pfm.get('thick')}, overlaps {pfm.get('overlaps')}", "",
             "blocked counterfactuals (penetration > 3 cm):"]
    for n, b in (pfm.get("block") or {}).items():
        lines.append(f"   {REG_NAME.get(b['region'], b['region']):26s} pen {b['pen']:+.2f} m  {'BLOCKED' if b['blocked'] else '-'}")
    ax.text(0, 1, "\n".join(lines[:24]), fontsize=8, va="top", family="monospace")
    fig.suptitle(title, fontsize=12, x=0.01, ha="left", weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def load_old(scene_id):
    V3B = NAT / "natural/v3B/scenes_v3"
    for f in V3B.glob("*/scenes.jsonl"):
        for l in open(f):
            if scene_id in l:
                s = json.loads(l)
                if s["scene"] == scene_id:
                    return s
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--set", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--windows", required=True); ap.add_argument("--howto", default=""); ap.add_argument("--hp", default="")
    ap.add_argument("--titles", default="")
    a = ap.parse_args()
    from pf_run import parse_hp
    hp = parse_hp(a.hp)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = {json.loads(l)["window"]: json.loads(l) for l in open(a.results)}
    S = {json.loads(l)["window"]: json.loads(l) for l in open(a.set)}
    titles = dict(t.split("=", 1) for t in a.titles.split("|") if "=" in t)
    for k, wid in enumerate(a.windows.split(",")):
        rec, w = R[wid], S[wid]
        r = rerun(w, hp)
        old = None
        if rec.get("old"):
            # the old scene shown: the one whose regional block count is highest (best case for the old generator)
            best = max(rec["old"], key=lambda o: sum(b["blocked"] for b in (o.get("block") or {}).values()))
            old = load_old(best["scene"])
        t = titles.get(wid, f"{w['group']}/{w['family']}: {wid}")
        scene_figure(rec, r, old, out / f"scene_{k:02d}_{w['family']}.png", t)
        if wid in a.howto.split(","):
            howto_figure(rec, r, out / f"howto_{k:02d}_{w['family']}.png", "How it's made: " + t)
        print("figure", wid, flush=True)


if __name__ == "__main__":
    main()
