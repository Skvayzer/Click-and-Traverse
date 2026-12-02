#!/usr/bin/env python3
"""E7: bundle the windows that scenes v1.1 skipped for chord < 0.5 m (non-dropped sources) for re-synthesis elsewhere.

  python scripts/e7_extract.py --v1-manifest /l/.../cos/scenes_v1/manifest.json --out OUT

Writes OUT/<source>/windows.jsonl (the library window record + the SONIC feasibility flag) and OUT/<source>/win/<id>.npz
(qw = world-frame 50 Hz qpos of the window, tracked = the SONIC rollout in the world frame, if any).
"""
import argparse, json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--v1-manifest", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.load(open(a.v1_manifest)); dropped = set(man["dropped_sources"])
    out = Path(a.out); tot = 0
    for folder, lib in zip(man["scene_folders"], man["libraries"]):
        name = Path(folder).name
        info = {}
        for l in open(Path(folder) / "windows.jsonl"):
            w = json.loads(l); info[w["window"]] = w
        (out / name / "win").mkdir(parents=True, exist_ok=True)
        n = 0; shards = {}
        with open(out / name / "windows.jsonl", "w") as fo:
            for l in open(Path(lib) / "windows.jsonl"):
                w = json.loads(l)
                i = info.get(w["id"])
                if i is None or i.get("skip") != "no_travel" or w["source"] in dropped:
                    continue
                if w["qpos_file"] not in shards:
                    shards = {w["qpos_file"]: np.load(w["qpos_file"], mmap_mode="r")}
                qw = np.asarray(shards[w["qpos_file"]][w["a"]:w["b"]], dtype=np.float32)
                tz = Path(folder) / "tracked" / f"{w['id']}.npz"
                extra = {"tracked": np.load(tz)["tracked"].astype(np.float32)} if tz.exists() else {}
                np.savez_compressed(out / name / "win" / f"{w['id']}.npz", qw=qw, **extra)
                w = dict(w); w["tracked_flag"] = i.get("tracked"); w["chord_v1"] = i.get("chord")
                fo.write(json.dumps(w) + "\n"); n += 1
        print(name, n, flush=True); tot += n
    print("DONE", tot)


if __name__ == "__main__":
    main()
