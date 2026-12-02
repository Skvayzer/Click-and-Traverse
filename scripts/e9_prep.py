#!/usr/bin/env python3
"""E9 (RSS 2027) data preparation that needs no new synthesis.

  python scripts/e9_prep.py subsets --cos-data /l/.../cos/planner_data_v1 --manifest /l/.../cos/scenes_v2/manifest.json \
      --splits /l/.../cos/splits_v2 --out /l/.../e9/data [--seed 0]
  python scripts/e9_prep.py c0off --v1-manifest /l/.../cos/scenes_v1/manifest.json --splits /l/.../cos/splits_v2 \
      --cos-index /l/.../cos/planner_data_v1/scene_index.json --out /l/.../e9/scenes/c0off [--seed 0]

subsets: one pass over the COS planner-data train shards writes filtered copies (the examples of a scene are fixed by the
  COS build, so a subset of scenes = a subset of examples, grids unchanged):
  k1        K = 1 instead of K = 6: only the first accepted fit of every event (scene tag e<i>k0) and one multi composite
            per window (multi0).
  s10/s25/s50  scaling: nested subsets of the *train takes* holding 10 / 25 / 50 % of the train-take mocap archive hours
            (library clips.jsonl seconds, the manifest's dropped retargeting sources excluded; takes in a seeded random
            order, prefix until the cumulative hours reach the share). s100 = COS.
  The held-out split ('test' = val takes) is linked unchanged (trainer monitoring only). OUT/<name>/info.json records the
  selection; OUT/subsets_summary.json the hours / scenes / examples per subset.
c0off: scenes v1.1 (before C0: not floor-levelled, no kinematic window removal), verified scenes of non-dropped sources;
  splits by the same take rule (splits_v2 take_split.json, else the same sha1 hash); the train scenes are subsampled
  (seeded) to the COS train scene count (scene_index.json), val/test kept. Writes OUT/<source>/scenes.jsonl (+ motions
  symlink to the v1 motions), OUT/splits/take_split.json and OUT/manifest.json for scripts/cos_planner_data.py.
"""
import argparse, collections, hashlib, json, random, re, sys, time
from pathlib import Path

import numpy as np

FILES = ("grid", "state", "chunk", "goal", "meta", "pose")


def take_of(clip):
    return re.sub(r"(__r\d+)$", "", clip)


def split_of(take):
    h = int(hashlib.sha1(take.encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else ("val" if h < 15 else "train")


def clip_of_scene(scene):
    return scene.rsplit("__", 2)[0]


def cmd_subsets(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    index = json.load(open(Path(a.cos_data) / "scene_index.json"))
    takes = json.load(open(Path(a.splits) / "take_split.json"))
    man = json.load(open(a.manifest)); dropped = set(man.get("dropped_sources", []))
    # archive hours per train take
    hours = collections.Counter()
    for lib in man["libraries"]:
        for l in open(Path(lib) / "clips.jsonl"):
            c = json.loads(l)
            if c["source"] in dropped:
                continue
            t = take_of(c["clip_id"])
            if takes.get(t, split_of(t)) == "train":
                hours[t] += c["seconds"] / 3600
    order = sorted(hours); random.Random(a.seed).shuffle(order)
    total = sum(hours.values()); cum = np.cumsum([hours[t] for t in order])
    sel = {}
    for p in (10, 25, 50):
        k = int(np.searchsorted(cum, p / 100 * total) + 1)
        sel[f"s{p}"] = set(order[:k])
    # scene-level selection
    keep = {n: np.zeros(len(index), bool) for n in ("k1", "s10", "s25", "s50")}
    for i, r in enumerate(index):
        if r.get("split") != "train" or r.get("scene") is None:
            continue
        tag = r["scene"].rsplit("__", 1)[1]
        keep["k1"][i] = bool(re.fullmatch(r"e\d+k0", tag)) or tag == "multi0"
        t = take_of(clip_of_scene(r["scene"]))
        for n in ("s10", "s25", "s50"):
            keep[n][i] = t in sel[n]
    # one pass over the train shards
    src = Path(a.cos_data) / "train"
    shards = sorted({p.name.split("_")[0] for p in src.glob("*_state.npy")})
    counts = collections.Counter()
    for n in keep:
        (out / n / "train").mkdir(parents=True, exist_ok=True)
        tl = out / n / "test"
        if not tl.exists():
            tl.symlink_to(Path(a.cos_data) / "test")
    t0 = time.time()
    for k in shards:
        meta = np.load(src / f"{k}_meta.npy")
        sid = meta[:, 0].astype(np.int64) - 1_000_000
        masks = {n: keep[n][sid] for n in keep}
        arrays = {f: np.load(src / f"{k}_{f}.npy", mmap_mode="r") for f in FILES}
        for n, m in masks.items():
            if not m.any():
                continue
            for f in FILES:
                np.save(out / n / "train" / f"{k}_{f}.npy", np.asarray(arrays[f][m]))
            counts[n] += int(m.sum())
        print(f"shard {k} {time.time() - t0:.0f}s {dict(counts)}", flush=True)
    info = json.load(open(Path(a.cos_data) / "info.json"))
    summ = {}
    for n in keep:
        scenes = int(keep[n].sum())
        h = sum(hours[t] for t in sel[n]) if n in sel else None
        summ[n] = dict(train_scenes=scenes, train_examples=counts[n], train_take_hours=round(h, 2) if h else None,
                       train_takes=len(sel[n]) if n in sel else None)
        i2 = dict(info); i2.update(e9_subset=n, e9_selection=summ[n], examples=dict(train=counts[n]))
        json.dump(i2, open(out / n / "info.json", "w"), indent=1)
    summ["total_train_take_hours"] = round(total, 2); summ["total_train_takes"] = len(order)
    summ["cos_train_scenes"] = int(sum(1 for r in index if r.get("split") == "train"))
    json.dump(summ, open(out / "subsets_summary.json", "w"), indent=1)
    print("DONE", json.dumps(summ), flush=True)


def cmd_c0off(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = json.load(open(a.v1_manifest)); dropped = set(man.get("dropped_sources", []))
    takes = json.load(open(Path(a.splits) / "take_split.json"))
    n_cos_train = sum(1 for r in json.load(open(a.cos_index)) if r["split"] == "train")
    rows = []
    for folder in man["scene_folders"]:
        for l in open(Path(folder) / "scenes.jsonl"):
            s = json.loads(l)
            if not s.get("verified") or s["source"] in dropped:
                continue
            t = take_of(s["clip"]); sp = takes.get(t, split_of(t)); takes.setdefault(t, sp)
            rows.append((folder, sp, s["scene"], l))
    train = [i for i, r in enumerate(rows) if r[1] == "train"]
    rng = random.Random(a.seed)
    keep_train = set(rng.sample(train, min(n_cos_train, len(train))))
    kept = collections.Counter(); folders = []
    files = {}
    for i, (folder, sp, scene, l) in enumerate(rows):
        if sp == "train" and i not in keep_train:
            continue
        name = Path(folder).name
        if name not in files:
            (out / name).mkdir(exist_ok=True)
            link = out / name / "motions"
            if not link.exists():
                link.symlink_to(Path(folder) / "motions")
            files[name] = open(out / name / "scenes.jsonl", "w"); folders.append(str(out / name))
        files[name].write(l if l.endswith("\n") else l + "\n"); kept[sp] += 1
    for f in files.values():
        f.close()
    (out / "splits").mkdir(exist_ok=True)
    json.dump(takes, open(out / "splits" / "take_split.json", "w"))
    m2 = dict(man); m2.update(schema="cos-scenes-v1-e9-c0off", scene_folders=folders,
                              e9=dict(train_pool=len(train), train_kept=len(keep_train), n_cos_train=n_cos_train,
                                      kept=dict(kept), seed=a.seed))
    json.dump(m2, open(out / "manifest.json", "w"), indent=1)
    print("DONE", json.dumps(m2["e9"]), flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subsets"); s.add_argument("--cos-data", required=True); s.add_argument("--manifest", required=True)
    s.add_argument("--splits", required=True); s.add_argument("--out", required=True); s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("c0off"); c.add_argument("--v1-manifest", required=True); c.add_argument("--splits", required=True)
    c.add_argument("--cos-index", required=True); c.add_argument("--out", required=True); c.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    (cmd_subsets if a.cmd == "subsets" else cmd_c0off)(a)


if __name__ == "__main__":
    main()
