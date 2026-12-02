#!/usr/bin/env python3
"""One mp4: old COS vs new PF-inverse placement, side by side, per showcase window (docs/cos_pf_inverse.md).

  python scripts/pf_video.py --results RUN/results.jsonl --set SET.jsonl --windows w1,w2,... --out video.mp4

Each window: a title card, then the motion at half speed. Columns: OLD (best old scene by block count, red dashed) |
NEW (black boxes on the field Phi, green). Rows: side view (x-z), top view (x-y). In both columns the same lazier
counterfactual bodies are drawn as coloured ghosts (region colours) at the frames where they differ from M; a ghost
that would hit a box is what "explains" the manoeuvre. NEW also shows -grad Phi (green) and M - q (black) arrows on
the deviating parts.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import pf_viz as V  # noqa: E402  (sets matplotlib Agg, CUDA_VISIBLE_DEVICES)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

FPS = 25
CARD_S = 2.5
BODY_COL = "#5a5a5a"
TXT = "#191919"


def hull(P):
    try:
        return P[ConvexHull(P).vertices]
    except Exception:
        return P


def body_polys(G, world, t, shapes, view):
    """2-D outlines of the proxy primitives `shapes` at frame t (orthographic projection)."""
    i, j = (0, 1) if view == "top" else (0, 2)
    c = G.compiled
    kind = {}
    for k, idx in c["indices"].items():
        for s in np.asarray(idx).tolist():
            kind[s] = k
    ang = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    circ = np.stack([np.cos(ang), np.sin(ang)], -1)
    out = []
    for s in shapes:
        k = kind.get(s)
        if k == "capsule":
            e = world["endpoints"][t, s][:, [i, j]]
            r = float(c["radii"][s])
            out.append(hull(np.concatenate([e[0] + r * circ, e[1] + r * circ])))
        elif k == "box":
            cen = world["centers"][t, s]; R = world["rotations"][t, s]; h = np.asarray(c["half_sizes"][s])
            sg = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float)
            corners = cen + (sg * h) @ R.T
            out.append(hull(corners[:, [i, j]]))
        else:
            r = float(c["radii"][s])
            out.append(world["centers"][t, s][[i, j]] + r * circ)
    return out


def to_np(world):
    return {k: (v.numpy() if hasattr(v, "numpy") else np.asarray(v)) for k, v in world.items()}


class Window:
    def __init__(self, rec, w, old_scene):
        import torch
        self.G, _, _ = V.env()
        self.rec, self.w = rec, w
        self.r = V.rerun(w)
        ctx = self.r["ctx"]
        self.ctx = ctx
        self.old = old_scene
        self.new_boxes = self.r["boxes"] or []
        wM, _ = self.G.primitives(torch.as_tensor(ctx.M, dtype=torch.float32))
        self.wM = to_np(wM)
        self.sig = [q for q in ctx.sig]
        for q in self.sig:
            q["_w"] = to_np(q["world"])
        self.T = len(ctx.M)
        # field slices (static backgrounds)
        self.field = {}
        if self.r["s1"] is not None and (self.r["s1"]["w"] > 1e-6).any():
            s1 = self.r["s1"]; act = s1["w"] > 1e-6
            cen = ctx.grid.center_of(s1["C"][act]); wt = s1["w"][act]
            top = cen[np.argmax(wt)]
            self.field["side"] = V.field_slice(self.r, "side", top[1])
            self.field["top"] = V.field_slice(self.r, "top", top[2])
            self.src = (cen, wt)
        else:
            self.src = None
        self.block_new = (rec.get("pf") or {}).get("block", {})
        ob = None
        if rec.get("old"):
            ob = max(rec["old"], key=lambda o: sum(b["blocked"] for b in (o.get("block") or {}).values()))
        self.block_old = (ob or {}).get("block", {})

    def limits(self, ax, view):
        V.view_limits(ax, self.ctx, [self.new_boxes, (self.old or {}).get("boxes", [])], view)
        ax.set_aspect("equal", adjustable="datalim")             # fill the panel, keep metric proportions


def draw_frame(fig, axes, W, t, title):
    from cat_mjlab.cos.pf_inverse import field_value
    G = W.G
    for ax in axes.ravel():
        ax.cla()
    fig.texts.clear()
    fig.text(0.01, 0.975, title, fontsize=12, weight="bold", color=TXT, va="top")
    fig.text(0.01, 0.945, f"t = {t * 0.02:4.2f} s  (half speed)    grey = M (the human motion, retargeted);  coloured ghost = "
             "the lazier counterfactual body at this frame;  a ghost that pokes into a box is blocked -> the box explains "
             "that part of the manoeuvre", fontsize=8.5, color=V.TXT2, va="top")
    for col, gen in enumerate(("old", "new")):
        for row, view in enumerate(("side", "top")):
            ax = axes[row, col]
            if gen == "new" and view in W.field:
                X, Y, F = W.field[view]
                if F.max() > 0:
                    ax.contourf(X, Y, F, levels=np.linspace(F.max() * 0.03, F.max(), 8), cmap=V.FIELD_CMAP, alpha=0.55,
                                zorder=1)
            V.m_sweep(W.ctx, view, ax)
            boxes = W.new_boxes if gen == "new" else (W.old or {}).get("boxes", [])
            if gen == "new":
                V.draw_boxes(ax, boxes, view, V.NEW_COL, label="new PF boxes")
            else:
                V.draw_boxes(ax, boxes, view, V.OLD_COL, ls="--", label="old COS boxes")
            # M body
            for p in body_polys(G, W.wM, t, range(G.n_shapes), view):
                ax.add_patch(Polygon(p, closed=True, fc=BODY_COL, ec="none", alpha=0.55, zorder=5))
            # counterfactual ghosts at this frame (parts that deviate now)
            blk = W.block_new if gen == "new" else W.block_old
            for q in W.sig:
                dm = q["dev_mask"][t]
                if not dm.any():
                    continue
                shapes = np.where(q["part"])[0]
                col_ = V.REG_COL.get(q["region"], "#8a8a8a")
                hit = bool(blk.get(q["name"], {}).get("blocked"))
                for p in body_polys(G, q["_w"], t, shapes, view):
                    ax.add_patch(Polygon(p, closed=True, fc=col_, ec=col_ if hit else "none", lw=0.8,
                                         alpha=0.35 if q["kind"] == "regional" else 0.18, zorder=4))
            # arrows (new): push of the field vs actual deviation on deviating primitives at this frame
            if gen == "new" and W.src is not None:
                P, DV = [], []
                for q in W.sig:
                    if q["kind"] != "regional":
                        continue
                    ss = np.where(q["dev_mask"][t])[0]
                    for s in ss[:8]:
                        P.append(W.wM["centers"][t, s]); DV.append(W.wM["centers"][t, s] - q["_w"]["centers"][t, s])
                if P:
                    P = np.array(P); DV = np.array(DV)
                    _, PU = field_value(P, W.src[0], W.src[1])
                    V.draw_arrows(ax, dict(points=P, push=PU, dev=DV), view, scale=0.2)
            W.limits(ax, view)
            name = "OLD (COS rules)" if gen == "old" else "NEW (potential field)"
            V.style(ax, f"{name} - {'side' if view == 'side' else 'top'} view", view)
            # block marks
            lines = []
            for q in W.sig:
                b = blk.get(q["name"])
                if b is None and gen == "old" and not W.block_old:
                    continue
                mark = "BLOCKED" if (b or {}).get("blocked") else "passes"
                lines.append(f"{V.REG_NAME.get(q['region'], q['region'])[:24]:24s} {mark}")
            if row == 0:
                if not lines:
                    lines = ["no old scene" if gen == "old" and not W.old else
                             ("no significant counterfactual" if not W.sig else "no scene")]
                ax.text(0.99, 0.98, "\n".join(dict.fromkeys(lines)), transform=ax.transAxes, ha="right", va="top",
                        fontsize=7, family="monospace", color=TXT,
                        bbox=dict(fc="white", ec="#cccccc", alpha=0.85, boxstyle="round,pad=0.3"), zorder=10)


def card(fig, lines):
    fig.clf()
    fig.text(0.06, 0.80, lines[0], fontsize=22, weight="bold", color=TXT, va="top")
    for k, l in enumerate(lines[1:]):
        fig.text(0.06, 0.68 - k * 0.06, l, fontsize=13, color=TXT, va="top")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--set", required=True)
    ap.add_argument("--windows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cards", default="", help="window=line1;line2|window=...")
    ap.add_argument("--stride", type=int, default=1, help="M frame stride (1 = half speed at 25 fps)")
    a = ap.parse_args()
    R = {json.loads(l)["window"]: json.loads(l) for l in open(a.results)}
    S = {json.loads(l)["window"]: json.loads(l) for l in open(a.set)}
    cards = {}
    for c in a.cards.split("|"):
        if "=" in c:
            k, v = c.split("=", 1); cards[k] = v.split(";")
    tmp = Path(tempfile.mkdtemp(prefix="pfvid_"))
    n = 0
    fig = plt.figure(figsize=(16, 9), dpi=100)

    def save():
        nonlocal n
        fig.savefig(tmp / f"f{n:05d}.png", dpi=100); n += 1

    card(fig, ["Old COS rules vs new potential-field placement",
               "Same motion window, same lazier counterfactual bodies, two obstacle generators.",
               "Left: old COS scene (best of its scenes by regional block count), red dashed boxes.",
               "Right: new scene (black boxes) on the inverse field Phi (green); arrows: field push (green) vs actual "
               "deviation (black).",
               "Coloured ghosts: the body if one part of the manoeuvre is relaxed (blue head/trunk up, orange left arm,",
               "aqua right arm, yellow foot lowered, pink torso un-rotated, violet bulge removed, grey default walk).",
               "A ghost that pokes into a box is BLOCKED: the box explains that part of the manoeuvre."])
    for _ in range(int(FPS * 5)):
        save()
    for wid in a.windows.split(","):
        rec, w = R[wid], S[wid]
        old = None
        if rec.get("old"):
            best = max(rec["old"], key=lambda o: sum(b["blocked"] for b in (o.get("block") or {}).values()))
            old = V.load_old(best["scene"])
        W = Window(rec, w, old)
        title = f"{w['group']}/{w['family']}: {wid}"
        card(fig, cards.get(wid, [title]) if wid in cards else [title, f"new status: {rec['status']}"])
        for _ in range(int(FPS * CARD_S)):
            save()
        fig.clf()
        axes = fig.subplots(2, 2, gridspec_kw=dict(left=0.04, right=0.99, top=0.90, bottom=0.05, hspace=0.25, wspace=0.08))
        for t in range(0, W.T, a.stride):
            draw_frame(fig, axes, W, t, cards.get(wid, [title])[0])
            save()
        fig.clf()
        print("video window", wid, n, flush=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(tmp / "f%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", a.out], check=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    tmp.rmdir()
    print("video", a.out, n / FPS, "s", flush=True)


if __name__ == "__main__":
    main()
