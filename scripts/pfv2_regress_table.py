#!/usr/bin/env python3
"""Before / after regression table of the unit cases (a)-(d) for the bug fixes after the Neon code review, the overlap
barrier and the 1 cm overlap tolerance.

Per case and configuration: outcome, geometric check, D-margin (MAP candidate and the number of candidates with
dmargin > 0), number of candidates rejected by the hard 4 cm thickness check (thick_ok = false) and by the overlap
check (overlap_ok = false), MAP topology and the lowest overhead-slab bottom of the MAP scene. Plus the overlap
histogram of the verified candidates (100 Hz verify passes after shrink and thick_ok): max overlap depth of the scene
over the pairs overlaps() checks, binned 0 (< 0.1 mm), 0-5 mm, 5-10 mm, > 10 mm.

  python scripts/pfv2_regress_table.py   (defaults: dirs under ~/nat_data/pfgen/v2)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

V2 = Path.home() / "nat_data/pfgen/v2"


def load(spec):
    """'unit_spec+unit_spec_d' -> merged cases (later dirs override earlier ones)."""
    cases = {}
    for d in spec.split("+"):
        cases.update(json.load(open(V2 / d / "results.json"))["cases"])
    return cases


BINS = ("0", "0–5 mm", "5–10 mm", "> 10 mm")


def depth_bin(d):
    return BINS[0] if d < 1e-4 else BINS[1] if d <= 0.005 else BINS[2] if d <= 0.010 else BINS[3]


def verified(x):
    f = x.get("finalize") or {}
    return bool(f.get("shrink", {}).get("ok")) and f.get("thick_ok") is not False


def depth(x):
    f = x["finalize"]
    return f["overlap_max"] if "overlap_max" in f else max(0., -f["overlap_min"]) if "overlap_min" in f else None


def row(c, k):
    m = c.get("map") or {}
    cands = c.get("candidates") or []
    dm = [x.get("parts", {}).get("dmargin") for x in cands if x.get("parts")]
    thick = sum(1 for x in cands if x.get("finalize") and x["finalize"].get("thick_ok") is False)
    ovl = sum(1 for x in cands if x.get("finalize") and x["finalize"].get("overlap_ok") is False)
    mp = None
    if m and m.get("restart") is not None:
        mp = next((x for x in cands if x.get("restart") == m["restart"]), None)
    slabs = [b["center"][2] - b["half"][2] for b in m.get("boxes", [])
             if b.get("role") == "main" and not b.get("support") and b["center"][2] - b["half"][2] > 0.5]
    chk = c.get("check") or {}
    geo = chk.get("geometric_pass", chk.get("pass"))
    return dict(case=k, outcome=c["outcome"], geometric=geo,
                dmargin_map=(mp or {}).get("parts", {}).get("dmargin") if mp else None,
                n_dmargin_pos=sum(1 for v in dm if v is not None and v > 0), n_cands=len(cands),
                thick_rejects=thick, overlap_rejects=ovl, n_ok=sum(1 for x in cands if x.get("ok")),
                n_empty=sum(1 for x in cands if x.get("reason") == "all structures off"), topo=m.get("topo"),
                slab_bottom=min(slabs) if slabs else None,
                reasons=(m.get("explain") or {}).get("reject_reasons"),
                verified=[dict(restart=x["restart"], depth=depth(x), ok=bool(x.get("ok")))
                          for x in cands if verified(x)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", nargs="+", default=["spec=unit_spec+unit_spec_d", "lean=unit_lean+unit_lean_d"])
    ap.add_argument("--after", nargs="+", default=["spec=unit_spec_fix", "lean=unit_lean_fix"])
    ap.add_argument("--barrier", nargs="+", default=["spec=unit_spec_ob", "lean=unit_lean_ob"],
                    help="after the overlap barrier (parent decision after the review fixes)")
    ap.add_argument("--tol", nargs="+", default=["spec=unit_spec_tol", "lean=unit_lean_tol"],
                    help="after the 1 cm overlap tolerance and the support-support barrier (parent, revised)")
    ap.add_argument("--out", default=str(V2 / "fix_review" / "regress_table.json"))
    a = ap.parse_args()
    out = {}
    tags = ("before", "after fixes", "after overlap barrier", "after tolerance")
    for tag, specs in zip(tags, (a.before, a.after, a.barrier, a.tol)):
        for s in specs:
            mode, d = s.split("=")
            try:
                cases = load(d)
            except FileNotFoundError:
                continue
            out.setdefault(mode, {})[tag] = [row(cases[k], k) for k in "abcd" if k in cases]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    hdr = ("| config | case | | outcome | geometric | dmargin (MAP) | cands dmargin > 0 | thick_ok rejects | overlap rejects "
           "| accepted / all-off / restarts | MAP topology | slab bottom (m) |")
    print(hdr); print("|" + "---|" * 12)
    for mode, d in out.items():
        for k in range(4):
            for tag in tags:
                rows = d.get(tag, [])
                if k >= len(rows):
                    continue
                r = rows[k]
                f = lambda v: "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
                print(f"| {mode} | ({r['case']}) | {tag} | {r['outcome']} | {f(r['geometric'])} | {f(r['dmargin_map'])} | "
                      f"{r['n_dmargin_pos']}/{r['n_cands']} | {r['thick_rejects']} | {r['overlap_rejects']} | "
                      f"{r['n_ok']} / {r['n_empty']} / {r['n_cands']} | "
                      f"{', '.join(r['topo']) if r['topo'] else '—'} | {f(r['slab_bottom'])} |")
    # compact view: one column per state
    def cell(r):
        if r is None:
            return "—"
        geo = "✓" if r["geometric"] else "✗"
        top = ", ".join(r["topo"]) if r["topo"] else ("θ* = ∅" if r["outcome"] == "REJECT" else "—")
        bot = f", bottom {r['slab_bottom']:.3f}" if r["slab_bottom"] is not None else ""
        return f"{r['outcome']} {geo}; {top}{bot}; thick {r['thick_rejects']}, overlap {r['overlap_rejects']}"
    print()
    print("| config | case | " + " | ".join(tags) + " |"); print("|" + "---|" * (2 + len(tags)))
    for mode, d in out.items():
        for k in range(4):
            rows = [d.get(t, [None] * 4)[k] if k < len(d.get(t, [])) else None for t in tags]
            case = next(r["case"] for r in rows if r is not None)
            print(f"| {mode} | ({case}) | " + " | ".join(cell(r) for r in rows) + " |")
    # overlap histogram of the verified candidates (verify passes after shrink, thick_ok), per state and config
    hist = {}
    print()
    print("| state | config | verify-passed | " + " | ".join(BINS) + " | max (mm) | accepted |")
    print("|" + "---|" * (5 + len(BINS)))
    for tag in tags[1:]:
        tot = {b: 0 for b in BINS}; nv = na = 0; mx = 0.
        for mode, d in out.items():
            vs = [v for r in d.get(tag, []) for v in r["verified"] if v["depth"] is not None]
            if not vs:
                continue
            hb = {b: sum(depth_bin(v["depth"]) == b for v in vs) for b in BINS}
            m_ = max(v["depth"] for v in vs); acc = sum(v["ok"] for v in vs)
            hist.setdefault(tag, {})[mode] = dict(n=len(vs), bins=hb, max=m_, accepted=acc,
                                                 per_case={r["case"]: [(v["restart"], v["depth"], v["ok"])
                                                                       for v in r["verified"]] for r in d[tag]})
            print(f"| {tag} | {mode} | {len(vs)} | " + " | ".join(str(hb[b]) for b in BINS) +
                  f" | {1e3 * m_:.1f} | {acc} |")
            for b in BINS:
                tot[b] += hb[b]
            nv += len(vs); na += acc; mx = max(mx, m_)
        if nv:
            hist[tag]["all"] = dict(n=nv, bins=tot, max=mx, accepted=na)
            print(f"| {tag} | **all** | {nv} | " + " | ".join(str(tot[b]) for b in BINS) + f" | {1e3 * mx:.1f} | {na} |")
    out["_overlap_hist"] = hist
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

