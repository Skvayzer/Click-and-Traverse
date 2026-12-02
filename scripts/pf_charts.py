#!/usr/bin/env python3
"""Summary charts of the old-vs-new comparison from pf_report.py's metrics.json.

  python scripts/pf_charts.py --metrics ART/metrics.json --out ART/charts

explanation.png  regional block rate (share of significant counterfactuals stopped by a box) per family and per region,
                 new vs old (best scene and mean over scenes), 95% take-clustered bootstrap CIs
status.png       new generator outcome shares per window group (SCENE / EMPTY / FAIL; REJECT never occurred)
checks.png       non-circular checks: Eq. 3 against the other generator's default walk, arm-down blocked on arms_raised,
                 distance of the deviating part to the nearest box
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NEW = "#257de0"      # categorical slot 1
OLD = "#f47230"      # categorical slot 2
THIRD = "#00b894"    # categorical slot 3
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FAMS = ("arms_raised", "high_step", "crawl", "duck", "detour", "sideways", "arms_in", "arms_tucked", "multi")
REGS = dict(D="D(M) default walk", blend50="blend 0.5", blend75="blend 0.75", upright="(a) head/trunk up",
            arm_L="(b) left arm down", arm_R="(c) right arm down", yaw="(d) torso un-rotated", feet="(e) foot lowered",
            lateral="(f) bulge removed")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def dots(ax, rows, title):
    """rows: list of (label, {gen: dict(value, lo, hi, n)})."""
    y = np.arange(len(rows))[::-1]
    for yi, (lab, d) in zip(y, rows):
        for gen, col, off, mk, fc in (("new", NEW, 0.16, "o", NEW), ("old_best", OLD, -0.04, "o", OLD),
                                      ("old_mean", OLD, -0.22, "o", "white")):
            m = d.get(gen)
            if not m or m.get("value") is None:
                continue
            ax.plot([100 * m["lo"], 100 * m["hi"]], [yi + off] * 2, color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(100 * m["value"], yi + off, mk, ms=8, mfc=fc, mec=col, mew=2, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{lab}  (n={(d.get('new') or d.get('old_best') or {}).get('n', 0)})" for lab, d in rows],
                       fontsize=9, color=INK)
    ax.set_xlim(-2, 102); ax.set_xlabel("significant counterfactuals stopped by a box (%)", fontsize=9, color=INK2)
    ax.set_title(title, fontsize=11, loc="left", color=INK)
    style(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    J = json.load(open(a.metrics)); M = J["metrics"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # 1 explanation
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw=dict(wspace=0.55))
    rows = [("all COS windows", M["block"]["cos"])] + [(f, M["block"].get(f"cos/{f}", {})) for f in FAMS]
    dots(axs[0], rows, "Per family (COS windows with >= 1 significant counterfactual)")
    rows = [(REGS[r], M.get(f"region_block_{r}", {}).get("cos", {})) for r in REGS if M.get(f"region_block_{r}", {}).get("cos")]
    dots(axs[1], rows, "Per relaxed region (COS windows where it is significant)")
    h = [plt.Line2D([], [], marker="o", color=NEW, mfc=NEW, lw=2, ms=8, label="new (potential field)"),
         plt.Line2D([], [], marker="o", color=OLD, mfc=OLD, lw=2, ms=8, label="old COS, best of its scenes"),
         plt.Line2D([], [], marker="o", color=OLD, mfc="white", mew=2, lw=2, ms=8, label="old COS, mean over its scenes")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.03, "Lines: 95% bootstrap CI over takes. Caveat: the new generator was fitted to these same "
             "counterfactuals, so its rate is partly circular; see checks.png for non-circular checks.", fontsize=8.5,
             color=INK2)
    fig.savefig(out / "explanation.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # 2 status shares
    groups = [("COS windows (old placed obstacles)", "cos"), ("no-event windows (old placed nothing)", "noevent"),
              ("straight walks (should stay EMPTY)", "walk"), ("gesture clips (should be REJECTED)", "gesture")]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    y = np.arange(len(groups))[::-1]
    for yi, (lab, g) in zip(y, groups):
        left = 0
        for st, col in (("SCENE", NEW), ("EMPTY", "#c2c2c2"), ("FAIL", OLD), ("REJECT", THIRD)):
            v = M.get(f"status_{st}", {}).get(g, {}).get("new", {}).get("value") or 0.
            if v <= 0:
                continue
            ax.barh(yi, 100 * v, left=left, color=col, height=0.6, edgecolor="white", linewidth=2)
            if v >= 0.06:
                ax.text(left + 50 * v, yi, f"{st} {100 * v:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="#ffffff" if col in (NEW, OLD) else "#0b0b0b")
            left += 100 * v
        n = M.get("status_SCENE", {}).get(g, {}).get("new", {}).get("n", 0)
        ax.text(101, yi, f"n={n}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([g[0] for g in groups], fontsize=9.5, color=INK)
    ax.set_xlim(0, 108); ax.set_xlabel("share of windows (%)", fontsize=9, color=INK2)
    ax.set_title("What the new generator does per window group (REJECT never fired)", fontsize=11, loc="left", color=INK)
    style(ax); ax.xaxis.grid(False)
    fig.savefig(out / "status.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # 3 non-circular checks
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.0), gridspec_kw=dict(wspace=1.05))
    ax = axs[0]
    rows = [("new scene stops OLD's default walk", M["eq3_oldD"]["cos"]["new"], NEW),
            ("old scene stops NEW's D* (mean)", M["eq3_Dstar"]["cos"]["old"], OLD),
            ("old scene stops NEW's D* (best)", M["eq3_Dstar"]["cos"]["old_best"], OLD)]
    for yi, (lab, m, col) in zip(range(len(rows))[::-1], rows):
        ax.plot([100 * m["lo"], 100 * m["hi"]], [yi] * 2, color=col, lw=2); ax.plot(100 * m["value"], yi, "o", color=col, ms=8)
    ax.set_yticks(range(len(rows))[::-1]); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_xlim(0, 102); ax.set_xlabel("%", fontsize=9, color=INK2)
    ax.set_title("Eq. 3: other generator's D hits a box", fontsize=10, loc="left"); style(ax)
    ax = axs[1]
    rows = []
    for f in ("arms_raised", "arms_in"):
        d = M.get("arm_any", {}).get(f"cos/{f}", {})
        rows += [(f"{f}: new", d.get("new"), NEW), (f"{f}: old best", d.get("old_best"), OLD)]
    for yi, (lab, m, col) in zip(range(len(rows))[::-1], rows):
        if m:
            ax.plot([100 * m["lo"], 100 * m["hi"]], [yi] * 2, color=col, lw=2); ax.plot(100 * m["value"], yi, "o", color=col, ms=8)
    ax.set_yticks(range(len(rows))[::-1]); ax.set_yticklabels([f"{r[0]} (n={(r[1] or {}).get('n', 0)})" for r in rows], fontsize=8.5)
    ax.set_xlim(0, 102); ax.set_xlabel("%", fontsize=9, color=INK2)
    ax.set_title("Arm-down (any size) hits a box", fontsize=10, loc="left"); style(ax)
    ax = axs[2]
    rows = [("deviating part -> box (new)", M["prox"]["cos"]["new"], NEW), ("deviating part -> box (old)", M["prox"]["cos"]["old"], OLD),
            ("raised hand -> box (new)", M["hand"]["cos"]["new"], NEW), ("raised hand -> box (old)", M["hand"]["cos"]["old"], OLD)]
    for yi, (lab, m, col) in zip(range(len(rows))[::-1], rows):
        ax.plot([100 * m["lo"], 100 * m["hi"]], [yi] * 2, color=col, lw=2); ax.plot(100 * m["value"], yi, "o", color=col, ms=8)
    ax.set_yticks(range(len(rows))[::-1]); ax.set_yticklabels([f"{r[0]} (n={r[1]['n']})" for r in rows], fontsize=8.5)
    ax.set_xlabel("mean distance (cm)", fontsize=9, color=INK2)
    ax.set_title("Box distance to moved part", fontsize=10, loc="left"); style(ax)
    fig.savefig(out / "checks.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    print("charts", out)


if __name__ == "__main__":
    main()
