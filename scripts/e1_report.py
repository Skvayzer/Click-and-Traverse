#!/usr/bin/env python3
"""E1 tables (markdown) from cos_planner_eval.py summaries: EVAL_ROOT/<mode>_<set>/summary.json.

  python e1_report.py EVAL_ROOT [--ref cos] > tables.md
"""
import argparse, json
from pathlib import Path

FAMS = ("duck", "crawl", "high_step", "sideways", "arms_in", "arms_tucked", "arms_raised", "detour", "multi")
LABEL = dict(v1="Planner v1", cos="COS (C2)", nocf="no-CF", ws="W\\S (SWAP-style)", anticf="anti-CF",
             cos1="COS seed 1", nocf1="no-CF seed 1", ws1="W\\S seed 1")


def pct(x):
    return f"{100 * x:.1f}"


def ci(p, scale=100, unit=""):
    return f"{scale * p['mean']:+.1f} [{scale * p['ci95'][0]:+.1f}, {scale * p['ci95'][1]:+.1f}]{unit}"


def pair(S, a, b):
    """paired stats of b - a (either key order in the summary)."""
    if f"{b} - {a}" in S["pairs"]:
        return S["pairs"][f"{b} - {a}"], 1
    if f"{a} - {b}" in S["pairs"]:
        return S["pairs"][f"{a} - {b}"], -1
    return None, 0


def flip(p, sgn):
    return dict(mean=sgn * p["mean"], ci95=sorted([sgn * p["ci95"][0], sgn * p["ci95"][1]]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--ref", default="cos")
    a = ap.parse_args()
    root = Path(a.root)
    for d in sorted(root.iterdir()):
        f = d / "summary.json"
        if not f.exists():
            continue
        S = json.load(open(f)); info = S["info"]
        names = [k for k in S if k not in ("info", "paired", "paired_bench", "pairs")]
        print(f"\n### {d.name}  (n = {info['n_cos']}; dropped: no scene {info['dropped_no_scene']}, "
              f"start collision {info['dropped_start_collision']})\n")
        print("| Planner | Chosen coll. (%) | Single (%) | Any-4 free (%) | Hand (%) | Goal err (cm) | Bench free (%) |")
        print("|---|---|---|---|---|---|---|")
        for n in names:
            c = S[n]["cos_all"]; bb = S[n].get("bench")
            print(f"| {LABEL.get(n, n)} | {pct(c['exact_collision_chosen'])} | {pct(c['exact_collision_single'])} | "
                  f"{pct(c['exact_any_of_k_free'])} | {pct(c['exact_hand_collision_chosen'])} | {100 * c['goal_err_m']:.1f} | "
                  f"{pct(bb['grid_free_chosen']) if bb else '-'} |")
        print(f"\nPaired differences vs {LABEL.get(a.ref, a.ref)} (other - ref, pp; goal error cm; 95 % CI):\n")
        print("| Planner | Chosen coll. | Single | Any-4 free | Hand | Goal err | Bench free |")
        print("|---|---|---|---|---|---|---|")
        for n in names:
            if n == a.ref:
                continue
            p, sgn = pair(S, a.ref, n)
            if p is None:
                continue
            row = [ci(flip(p[m], sgn)) for m in ("exact_collision_chosen", "exact_collision_single",
                                                    "exact_any_of_k_free", "exact_hand_collision_chosen", "goal_err_m")]
            bf = ci(flip(p["bench_grid_free_chosen"], sgn)) if "bench_grid_free_chosen" in p else "-"
            print(f"| {LABEL.get(n, n)} | " + " | ".join(row) + f" | {bf} |")
        print("\nPer family, chosen-chunk exact collision (%):\n")
        fams = [f for f in FAMS if f"cos_{f}" in S[names[0]]]
        print("| Planner | " + " | ".join(f"{f} (n={S[names[0]][f'cos_{f}']['n']})" for f in fams) + " |")
        print("|---|" + "---|" * len(fams))
        for n in names:
            print(f"| {LABEL.get(n, n)} | " + " | ".join(pct(S[n][f"cos_{f}"]["exact_collision_chosen"]) for f in fams) + " |")
        for n in names:
            if n == a.ref:
                continue
            p, sgn = pair(S, a.ref, n)
            if p is None:
                continue
            pf = p["per_family_exact_collision_chosen"]
            print(f"| {LABEL.get(n, n)} - {LABEL.get(a.ref, a.ref)} (pp) | " +
                  " | ".join(ci(flip(pf[f], sgn)) for f in fams) + " |")


if __name__ == "__main__":
    main()
