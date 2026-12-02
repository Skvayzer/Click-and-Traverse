#!/usr/bin/env python3
"""E7: balanced held-out test set (>= N scenes per family) from scene sets built with the realism bounds inside acceptance.

  python scripts/e7_testset.py --manifests A/manifest.json [B/manifest.json ...] --take-split take_split.json --out OUT \
      [--per-family 20] [--max-chord 2.5]

Candidates: verified scenes of test takes (take_split.json, else the sha1 rule of scripts/cos_splits.py). Two tiers:
(1) feasible = SONIC-tracked window and the re-anchored tracked posture clears every box (tracked_clear >= 0) — usable by
the closed-loop harnesses; (2) verified only — usable by the kinematic planner evaluation. Per family, tier 1 first, at most
one scene per window and two per take on the first pass, then up to 3 per window / 6 per take (C1 amendment rule), then
tier 2, until N. --max-chord optionally restricts to windows the 20 s harness episode can traverse (chord <= 2.5 m).
Writes OUT/test_balanced.jsonl and OUT/summary.json (available and picked per family and tier).
"""
import argparse, collections, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
FAMS = ("duck", "crawl", "high_step", "sideways", "arms_in", "arms_tucked", "arms_raised", "detour", "multi")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True); ap.add_argument("--take-split", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--per-family", type=int, default=20)
    ap.add_argument("--max-chord", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from cos_splits import split_of, take_of
    takes = json.load(open(a.take_split))
    cand = collections.defaultdict(lambda: {1: [], 2: []})
    for mf in a.manifests:
        for folder in json.load(open(mf))["scene_folders"]:
            for l in open(Path(folder) / "scenes.jsonl"):
                s = json.loads(l)
                if not s.get("verified"):
                    continue
                t = take_of(s["clip"])
                if takes.get(t, split_of(t)) != "test":
                    continue
                if a.max_chord and s["chord"]["length"] > a.max_chord:
                    continue
                feas = bool(s.get("tracked")) and s.get("tracked_clear") is not None and s["tracked_clear"] >= 0
                cand[s["family"]][1 if feas else 2].append(dict(
                    scene=s["scene"], window=s["window"], take=t, family=s["family"], source=s["source"], folder=folder,
                    feasible=feas, chord=s["chord"]["length"], frame=s["chord"].get("frame", "chord"),
                    realistic=s["quality"].get("realistic")))
    rng = random.Random(a.seed)
    used_w, used_t = collections.Counter(), collections.Counter()
    picked, summ = [], {}
    for fam in FAMS:
        got = []
        for tier in (1, 2):
            pool = cand[fam][tier][:]; rng.shuffle(pool)
            for per_w, per_t in ((1, 2), (3, 6)):
                for c in pool:
                    if len(got) >= a.per_family:
                        break
                    if c.get("_u") or used_w[c["window"]] >= per_w or used_t[c["take"]] >= per_t:
                        continue
                    c["_u"] = True; used_w[c["window"]] += 1; used_t[c["take"]] += 1; got.append(c)
        for c in got:
            c.pop("_u", None)
        picked += got
        summ[fam] = dict(available_feasible=len(cand[fam][1]), available_verified_only=len(cand[fam][2]),
                         windows=len({c["window"] for t in (1, 2) for c in cand[fam][t]}),
                         picked=len(got), picked_feasible=sum(c["feasible"] for c in got),
                         short_chord_frame=sum(c["frame"] != "chord" for c in got))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "test_balanced.jsonl", "w") as fo:
        for c in picked:
            fo.write(json.dumps(c) + "\n")
    json.dump(dict(per_family=a.per_family, max_chord=a.max_chord, manifests=a.manifests, families=summ,
                   total=len(picked)), open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
