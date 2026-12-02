#!/usr/bin/env python3
"""Natural-motion tuning set "val-R" (docs/cos_natural_motion.md, S1): COS scenes from VAL takes only (cos_splits.py split
hash), with the test-200 selection rules (verified, SONIC-tracked and clear, chord <= 2.5 m, one scene per window, <= 2 per
take), family-balanced up to --per-family scenes. No take of val-R is a test take, so tuning on it never sees test-200.

  python scripts/nat_val_set.py --manifest /l/.../cos/scenes_v2/manifest.json --out /l/.../cos/natural/sets/valR.jsonl
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cos_splits import FAMS, split_of, take_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=20); ap.add_argument("--max-chord", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--split", default="val")
    a = ap.parse_args()
    cand = collections.defaultdict(list)
    for folder in json.load(open(a.manifest))["scene_folders"]:
        for line in open(Path(folder) / "scenes.jsonl"):
            s = json.loads(line)
            if not s.get("verified"):
                continue
            t = take_of(s["clip"])
            if split_of(t) != a.split:
                continue
            if s.get("tracked") and s.get("tracked_clear") is not None and s["tracked_clear"] >= 0 \
                    and s["chord"]["length"] <= a.max_chord:
                cand[s["family"]].append(dict(scene=s["scene"], window=s["window"], take=t, family=s["family"],
                                              source=s["source"], folder=folder))
    rng = random.Random(a.seed)
    used_w, per_take, pick = collections.Counter(), collections.Counter(), {}
    for f in FAMS:
        rng.shuffle(cand[f])
        got = []
        for c in cand[f]:
            if len(got) >= a.per_family:
                break
            if used_w[c["window"]] or per_take[c["take"]] >= 2:
                continue
            got.append(c); used_w[c["window"]] += 1; per_take[c["take"]] += 1
        pick[f] = got
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fo:
        for f in FAMS:
            for c in pick[f]:
                fo.write(json.dumps(c) + "\n")
    print(json.dumps(dict(split=a.split, n=sum(len(v) for v in pick.values()), per_family={f: len(pick[f]) for f in FAMS},
                          candidates={f: len(cand[f]) for f in FAMS}, takes=len(per_take))))


if __name__ == "__main__":
    main()
