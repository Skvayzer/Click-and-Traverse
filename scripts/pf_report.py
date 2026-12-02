#!/usr/bin/env python3
"""Old COS vs new PF-inverse placement on the comparison set: metrics with take-clustered bootstrap CIs.

  python scripts/pf_report.py --results ~/nat_data/pfgen/runs/compare/results.jsonl --out DIR

Writes DIR/metrics.json (nested), DIR/metrics.csv (metric, subset, generator, n, value, lo, hi) and prints a Markdown
summary. Definitions follow the pre-registration in docs/cos_pf_inverse.md (section "Metrics"):

  status            new generator: SCENE / EMPTY (no significant counterfactual) / REJECT (u > u_max) / FAIL
                    (explainable but no box set passed the 100 Hz check) / ERROR
  block             share of a window's significant counterfactuals whose relaxed body penetrates an obstacle box by
                    > 3 cm; new = 0 when the new generator produced no scene; old = mean over the window's old scenes
                    (old_mean) and the best one (old_best)
  explains_all      every significant counterfactual blocked
  region block      per region (D phases, blends, upright, arm_L, arm_R, yaw, feet, lateral), over windows where it is
                    significant
  eq3_oldD          the scene stops the OLD generator's stored D by > 3 cm while M stays >= 5 cm clear (non-circular
                    for new; by construction ~1 for old)
  eq3_Dstar         the main boxes stop the new generator's D* by > 3 cm (non-circular for old)
  arm_any           arms families: the arm-down relaxation (significant or not, dev >= 10 cm) penetrates a box > 3 cm
  prox              distance from the most-deviating significant regional part (its deviating frames) to the nearest
                    main box; hand_box: raised hand to the nearest main box at the raised frames
  valid             M >= 5 cm clear at 100 Hz (Eq. 1) and supported, thick (>= 4 cm), no overlaps
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

FAMS = ("arms_raised", "high_step", "crawl", "duck", "detour", "sideways", "arms_in", "arms_tucked", "multi")
REGS = ("D", "blend50", "blend75", "upright", "arm_L", "arm_R", "yaw", "feet", "lateral")
ARM_FAMS = ("arms_raised", "arms_in", "arms_tucked")
B = 2000


def boot(vals, takes, fn=np.mean, b=B, seed=0):
    """Take-clustered percentile bootstrap of fn over windows; vals may contain None (dropped)."""
    keep = [(v, t) for v, t in zip(vals, takes) if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not keep:
        return dict(n=0, value=None, lo=None, hi=None)
    v = np.array([k[0] for k in keep], float); t = np.array([k[1] for k in keep])
    ut = np.unique(t); idx = {u: np.where(t == u)[0] for u in ut}
    rng = np.random.default_rng(seed)
    est = []
    for _ in range(b):
        pick = rng.choice(ut, len(ut))
        ii = np.concatenate([idx[u] for u in pick])
        est.append(fn(v[ii]))
    lo, hi = np.percentile(est, [2.5, 97.5])
    return dict(n=int(len(v)), n_takes=int(len(ut)), value=float(fn(v)), lo=float(lo), hi=float(hi))


def block_frac(m):
    if not m or not m.get("block"):
        return None
    b = m["block"]
    return float(np.mean([x["blocked"] for x in b.values()]))


def region_block(m, reg):
    if not m or not m.get("block"):
        return None
    b = [x["blocked"] for x in m["block"].values() if x["region"] == reg]
    return float(np.mean(b)) if b else None


def sig_regions(r):
    return {c["region"] for c in r["cf"] if c["sig"]}


def new_metrics(r):
    """New generator's per-window metrics; zeros when the window is explainable but produced no scene."""
    return r.get("pf") if r["status"] == "SCENE" else None


def per_window(r):
    """Flatten one result record into per-generator metric dicts."""
    sig = [c for c in r["cf"] if c["sig"]]
    out = dict(window=r["window"], take=r["take"], group=r["group"], family=r["family"], status=r["status"],
               n_sig=len(sig), seconds=r.get("seconds"), u=r.get("u"))
    nm = new_metrics(r)
    # explanation (new = 0 if no scene but significant counterfactuals exist)
    if sig:
        out["new_block"] = block_frac(nm) if nm else 0.
        out["new_all"] = float(out["new_block"] == 1.) if nm else 0.
        for reg in sig_regions(r):
            out[f"new_reg_{reg}"] = (region_block(nm, reg) or 0.) if nm else 0.
    olds = r.get("old") or []
    olds = [o for o in olds if o.get("n_main", 0) > 0]
    if olds and sig:
        bf = [block_frac(o) for o in olds]
        out["old_block_mean"] = float(np.mean(bf)); out["old_block_best"] = float(np.max(bf))
        out["old_all_mean"] = float(np.mean([b == 1. for b in bf])); out["old_all_best"] = float(max(b == 1. for b in bf))
        for reg in sig_regions(r):
            rb = [region_block(o, reg) for o in olds]
            out[f"old_reg_{reg}"] = float(np.mean(rb)); out[f"oldbest_reg_{reg}"] = float(np.max(rb))
    # validity / plausibility / boxes per scene
    if nm:
        out.update(new_valid=float(nm.get("valid", False)), new_eq1=float(nm.get("eq1", False)),
                   new_m_clear=nm.get("m_clear"), new_eq3=float(nm.get("eq3_pen", False)),
                   new_eq3_Dstar=float(nm.get("eq3_pen_Dstar", False)), new_n_main=nm.get("n_main"),
                   new_n_boxes=len(r.get("pf_boxes") or []), new_supported=float(nm.get("supported", False)),
                   new_thick=float(nm.get("thick", False)), new_overlap0=float(nm.get("overlaps", 1) == 0),
                   new_prox=nm.get("prox"), new_hand=nm.get("hand_box"), new_eq2=float(nm.get("eq2", False)))
        al = nm.get("align") or {}
        out["new_align"] = al.get("cos"); out["new_felt"] = al.get("felt")
        if r.get("pf_vs_oldD"):
            out["new_eq3_oldD"] = float(r["pf_vs_oldD"]["eq3_pen"])
    if olds:
        def om(key, f=float):
            v = [o.get(key) for o in olds]
            v = [f(x) for x in v if x is not None]
            return float(np.mean(v)) if v else None
        out.update(old_valid=om("valid"), old_eq1=om("eq1"), old_m_clear=om("m_clear"), old_eq3=om("eq3_pen"),
                   old_eq3_Dstar=om("eq3_pen_Dstar"), old_n_main=om("n_main"), old_supported=om("supported"),
                   old_thick=om("thick"), old_overlap0=om("overlaps", lambda x: x == 0), old_prox=om("prox"),
                   old_hand=om("hand_box"), old_eq2=om("eq2"))
        out["old_eq3_Dstar_best"] = float(max(bool(o.get("eq3_pen_Dstar")) for o in olds))
        al = [o.get("align") or {} for o in olds]
        c = [a.get("cos") for a in al if a.get("cos") is not None]
        out["old_align"] = float(np.mean(c)) if c else None
        f = [a.get("felt") for a in al if a.get("felt") is not None]
        out["old_felt"] = float(np.mean(f)) if f else None
    # arm-down relaxation stopped by any box (significant or not), arms families
    if r["family"] in ARM_FAMS:
        def arm_any(m):
            if not m or not m.get("block_any"):
                return None
            a = [x for x in m["block_any"].values() if x["region"] in ("arm_L", "arm_R")]
            return float(any(x["blocked"] for x in a)) if a else None
        if nm:
            out["new_arm_any"] = arm_any(nm)
        elif any(c["region"] in ("arm_L", "arm_R") and c["dev"] >= 0.10 for c in r["cf"]):
            out["new_arm_any"] = 0.
        if olds:
            v = [arm_any(o) for o in olds]
            v = [x for x in v if x is not None]
            if v:
                out["old_arm_any_mean"] = float(np.mean(v)); out["old_arm_any_best"] = float(max(v))
    return out


def summarize(W):
    M = collections.OrderedDict()

    def add(metric, subset, gen, vals, takes, fn=np.mean):
        M.setdefault(metric, collections.OrderedDict()).setdefault(subset, {})[gen] = boot(vals, takes, fn)

    groups = collections.defaultdict(list)
    for w in W:
        groups[w["group"]].append(w)
        if w["group"] == "cos":
            groups["cos/" + w["family"]].append(w)
    # status shares (new)
    for g, ws in groups.items():
        for st in ("SCENE", "EMPTY", "REJECT", "FAIL", "ERROR"):
            add(f"status_{st}", g, "new", [float(w["status"] == st) for w in ws], [w["take"] for w in ws])
    for g, ws in groups.items():
        T = [w["take"] for w in ws]
        # explanation
        for gen, key in (("new", "new_block"), ("old_mean", "old_block_mean"), ("old_best", "old_block_best")):
            add("block", g, gen, [w.get(key) for w in ws], T)
        for gen, key in (("new", "new_all"), ("old_mean", "old_all_mean"), ("old_best", "old_all_best")):
            add("explains_all", g, gen, [w.get(key) for w in ws], T)
        # paired difference new - old_best on windows that have both
        pair = [(w["new_block"] - w["old_block_best"], w["take"]) for w in ws
                if w.get("new_block") is not None and w.get("old_block_best") is not None]
        if pair:
            add("block_diff_new_minus_oldbest", g, "paired", [p[0] for p in pair], [p[1] for p in pair])
        for reg in REGS:
            for gen, pre in (("new", "new_reg_"), ("old_mean", "old_reg_"), ("old_best", "oldbest_reg_")):
                v = [w.get(pre + reg) for w in ws]
                if any(x is not None for x in v):
                    add(f"region_block_{reg}", g, gen, v, T)
        # validity etc.
        for m in ("valid", "eq1", "eq3", "eq3_Dstar", "supported", "thick", "overlap0", "eq2", "n_main", "prox", "hand",
                  "align", "felt", "m_clear"):
            for gen in ("new", "old"):
                v = [w.get(f"{gen}_{m}") for w in ws]
                if any(x is not None for x in v):
                    add(m, g, gen, v, T)
        v = [w.get("new_eq3_oldD") for w in ws]
        if any(x is not None for x in v):
            add("eq3_oldD", g, "new", v, T)
        v = [w.get("old_eq3_Dstar_best") for w in ws]
        if any(x is not None for x in v):
            add("eq3_Dstar", g, "old_best", v, T)
        v = [w.get("new_n_boxes") for w in ws]
        if any(x is not None for x in v):
            add("n_boxes_total", g, "new", v, T)
        for gen, key in (("new", "new_arm_any"), ("old_mean", "old_arm_any_mean"), ("old_best", "old_arm_any_best")):
            v = [w.get(key) for w in ws]
            if any(x is not None for x in v):
                add("arm_any", g, gen, v, T)
        add("seconds", g, "new", [w["seconds"] for w in ws if w.get("seconds") is not None],
            [w["take"] for w in ws if w.get("seconds") is not None])
    return M


def falsifiers(W, M):
    out = {}
    ar = [w for w in W if w["family"] == "arms_raised" and w["status"] == "SCENE" and w.get("new_hand") is not None]
    far = [w["new_hand"] > 0.25 for w in ar]
    out["F1_arms_raised_hand_far"] = dict(
        n_scenes_with_raised_hand=len(ar), share_far=float(np.mean(far)) if far else None,
        n_arms_raised=sum(w["family"] == "arms_raised" for w in W),
        n_arms_raised_scene=sum(w["family"] == "arms_raised" and w["status"] == "SCENE" for w in W),
        verdict=("untestable (< 5 scenes)" if len(ar) < 5 else ("FAIL" if np.mean(far) > 0.30 else "pass")))
    wk = [w for w in W if w["group"] == "walk"]
    e = float(np.mean([w["status"] == "EMPTY" for w in wk])) if wk else None
    ns = float(np.mean([w["status"] != "SCENE" for w in wk])) if wk else None
    out["F2_walks_empty"] = dict(n=len(wk), empty=e, no_scene=ns, verdict=None if e is None else ("pass" if e >= 0.90 else "FAIL"))
    ex = [w for w in W if w["status"] in ("SCENE", "FAIL")]
    bad = [w["status"] == "FAIL" or not w.get("new_valid", 0.) for w in ex]
    out["F3_explainable_without_verified_scene"] = dict(
        n_explainable=len(ex), share=float(np.mean(bad)) if bad else None,
        verdict=None if not bad else ("FAIL" if np.mean(bad) > 0.25 else "pass"))
    return out


def fmt(d, pct=True):
    if not d or d.get("value") is None:
        return "-"
    if pct:
        return f"{100 * d['value']:.0f}% [{100 * d['lo']:.0f}, {100 * d['hi']:.0f}] (n={d['n']})"
    return f"{d['value']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}] (n={d['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = [json.loads(l) for l in open(a.results)]
    W = [per_window(r) for r in R if r["status"] != "ERROR"] + \
        [dict(window=r["window"], take=r["take"], group=r["group"], family=r["family"], status="ERROR", n_sig=0)
         for r in R if r["status"] == "ERROR"]
    M = summarize(W)
    F = falsifiers(W, M)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter((w["group"], w["family"], w["status"]) for w in W)
    json.dump(dict(n_windows=len(W), status_counts={"/".join(k): v for k, v in sorted(counts.items())},
                   falsifiers=F, metrics=M), open(out / "metrics.json", "w"), indent=1)
    with open(out / "metrics.csv", "w", newline="") as f:
        cw = csv.writer(f); cw.writerow(["metric", "subset", "generator", "n", "n_takes", "value", "lo95", "hi95"])
        for m, subs in M.items():
            for s, gens in subs.items():
                for g, d in gens.items():
                    cw.writerow([m, s, g, d["n"], d.get("n_takes"), d["value"], d["lo"], d["hi"]])
    with open(out / "per_window.jsonl", "w") as f:
        for w in W:
            f.write(json.dumps(w) + "\n")
    # console summary
    print("status counts:"); [print(f"  {k}: {v}") for k, v in sorted(counts.items())]
    print("\nfalsifiers:", json.dumps(F, indent=1))
    print("\n| subset | block new | block old mean | block old best | explains-all new | explains-all old best |")
    print("|---|---|---|---|---|---|")
    for s in ["cos"] + [f"cos/{f}" for f in FAMS] + ["noevent", "gesture", "walk"]:
        b = M.get("block", {}).get(s, {}); e = M.get("explains_all", {}).get(s, {})
        print(f"| {s} | {fmt(b.get('new'))} | {fmt(b.get('old_mean'))} | {fmt(b.get('old_best'))} | "
              f"{fmt(e.get('new'))} | {fmt(e.get('old_best'))} |")
    print("\n| region (cos) | new | old mean | old best |\n|---|---|---|---|")
    for reg in REGS:
        d = M.get(f"region_block_{reg}", {}).get("cos", {})
        if d:
            print(f"| {reg} | {fmt(d.get('new'))} | {fmt(d.get('old_mean'))} | {fmt(d.get('old_best'))} |")
    print("\n| metric (cos) | new | old |\n|---|---|---|")
    for m in ("valid", "eq1", "eq3", "eq3_Dstar", "eq2", "supported", "thick", "overlap0"):
        d = M.get(m, {}).get("cos", {})
        print(f"| {m} | {fmt(d.get('new'))} | {fmt(d.get('old'))} |")
    for m in ("n_main", "prox", "hand", "align", "felt", "m_clear"):
        d = M.get(m, {}).get("cos", {})
        print(f"| {m} | {fmt(d.get('new'), False)} | {fmt(d.get('old'), False)} |")
    print(f"| eq3_oldD (new) | {fmt(M.get('eq3_oldD', {}).get('cos', {}).get('new'))} | (old ~1 by construction) |")
    print(f"| eq3_Dstar best-of-old | | {fmt(M.get('eq3_Dstar', {}).get('cos', {}).get('old_best'))} |")
    for s in ("cos/arms_raised", "cos/arms_in", "cos/arms_tucked"):
        d = M.get("arm_any", {}).get(s, {})
        print(f"| arm_any {s} | {fmt(d.get('new'))} | mean {fmt(d.get('old_mean'))} best {fmt(d.get('old_best'))} |")
    for s in ("cos", "noevent", "walk", "gesture"):
        d = M.get("seconds", {}).get(s, {}).get("new")
        v = [w["seconds"] for w in W if w["group"] == s.split("/")[0] and w.get("seconds") is not None]
        if v:
            print(f"runtime {s}: mean {np.mean(v):.1f}s median {np.median(v):.1f}s p95 {np.percentile(v, 95):.1f}s "
                  f"max {np.max(v):.1f}s (n={len(v)})")


if __name__ == "__main__":
    main()
