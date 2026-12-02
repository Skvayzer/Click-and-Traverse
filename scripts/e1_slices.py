#!/usr/bin/env python3
"""E1 post-hoc slices of cos_planner_eval.py per-situation results: chosen-chunk exact collision by family group,
paired scene-bootstrap 95 % CIs (same resampling as the eval script).

  python e1_slices.py EVAL_DIR/per_situation.npz --pairs cos:ws cos:nocf cos:v1 [--json OUT.json]
"""
import argparse, json
import numpy as np

FAMS = ("duck", "crawl", "high_step", "sideways", "arms_in", "arms_tucked", "arms_raised", "detour", "multi")
SLICES = {"all": None, "vertical (duck, crawl, high_step)": [0, 1, 2],
          "lateral (sideways, arms_in, arms_tucked, arms_raised, detour)": [3, 4, 5, 6, 7], "multi": [8],
          "all except crawl, high_step": [0, 3, 4, 5, 6, 7, 8]}


def boot(d, g, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(g); idx = {x: np.nonzero(g == x)[0] for x in ug}; ms = []
    for _ in range(n):
        p = rng.choice(ug, len(ug)); ii = np.concatenate([idx[x] for x in p]); ms.append(d[ii].mean())
    return [float(x) for x in np.percentile(ms, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    z = np.load(a.npz); fam = z["fam"]; g = z["scene"]
    names = sorted({k.split("_cos_exact_clear_chosen")[0] for k in z.files if k.endswith("_cos_exact_clear_chosen")})
    col = {n: (z[f"{n}_cos_exact_clear_chosen"] < 0).astype(float) for n in names}
    out = {}
    for sname, fams in SLICES.items():
        m = np.ones(len(fam), bool) if fams is None else np.isin(fam, fams)
        row = dict(n=int(m.sum()), rates={n: round(100 * col[n][m].mean(), 1) for n in names})
        for p in a.pairs:
            x, y = p.split(":"); d = col[x][m] - col[y][m]; lo, hi = boot(d, g[m])
            row[f"{x}-{y}"] = [round(100 * d.mean(), 1), round(100 * lo, 1), round(100 * hi, 1)]
        out[sname] = row
        print(f"{sname:62s} n={row['n']:4d} " + " ".join(f"{k}={v}" for k, v in row["rates"].items()) + " | " +
              " | ".join(f"{p.replace(':', '-')} {row[p.replace(':', '-')][0]:+.1f} [{row[p.replace(':', '-')][1]:+.1f}, "
                         f"{row[p.replace(':', '-')][2]:+.1f}]" for p in a.pairs))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
