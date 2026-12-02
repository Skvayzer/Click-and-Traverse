#!/usr/bin/env python3
"""E7: scene set holding only the balanced test scenes (scripts/e7_testset.py output), for a planner-data build whose
cos_test split is the balanced test set.

  python scripts/e7_baldata.py --list test_balanced.jsonl --map LABPREFIX=CLUSTERPREFIX [...] --take-split T --out OUT
Also writes OUT/splits/take_split.json (T + the sha1 rule for takes T lacks).
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", required=True); ap.add_argument("--map", action="append", default=[])
    ap.add_argument("--out", required=True); ap.add_argument("--take-split", required=True)
    a = ap.parse_args()
    from cos_splits import split_of, take_of
    takes = json.load(open(a.take_split))
    maps = [m.split("=", 1) for m in a.map]
    fix = lambda p: next((p.replace(x, y) for x, y in maps if p.startswith(x)), p)
    want = collections.defaultdict(set)
    for l in open(a.list):
        c = json.loads(l); want[fix(c["folder"])].add(c["scene"]); takes.setdefault(c["take"], split_of(c["take"]))
    out = Path(a.out); folders = []; n = 0
    for i, (folder, scenes) in enumerate(sorted(want.items())):
        d = out / f"{i:02d}_{Path(folder).parent.name}_{Path(folder).name}"; d.mkdir(parents=True, exist_ok=True)
        if not (d / "motions").exists():
            (d / "motions").symlink_to(Path(folder) / "motions")
        with open(d / "scenes.jsonl", "w") as fo:
            for l in open(Path(folder) / "scenes.jsonl"):
                if json.loads(l)["scene"] in scenes:
                    fo.write(l if l.endswith("\n") else l + "\n"); n += 1
        folders.append(str(d))
    (out / "splits").mkdir(exist_ok=True); json.dump(takes, open(out / "splits" / "take_split.json", "w"))
    json.dump(dict(schema="cos-scenes-e7-balanced-test", scene_folders=folders, list=a.list), open(out / "manifest.json", "w"), indent=1)
    print("DONE", n, "scenes in", len(folders), "folders")


if __name__ == "__main__":
    main()
