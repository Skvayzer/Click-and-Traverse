#!/usr/bin/env python3
"""eval-more-scenes (docs/cos_eval_more_scenes.md): harness banks + fixed starts for the new evaluation sets.

  # procedural OOD set: 5 archetypes x 24 corridor scenes, parameters drawn inside the COS family p5-p95 ranges
  python scripts/evalmore_bank.py proc-specs --per-archetype 24 --seed 20261202 --out specs_proc.jsonl
  python scripts/evalmore_bank.py build --kind proc --specs specs_proc.jsonl --base-manifest <tablegap_v1_packed>/manifest.json \
      --output <EM>/proc/bank_packed --starts <EM>/proc/starts
  # table band: the 48 table-band-passage scenes (not in tablegap_v1) re-generated from their scene.json and checked
  # byte-for-byte against the original field hashes; the 16 forward-protected table-edge scenes are already in tablegap_v1
  python scripts/evalmore_bank.py build --kind tb --specs tb_records.jsonl --spec-dir <dir of <scene_id>/scene.json> ...
  # COS balanced: cos_bank.write_case per selected scene (C4 conventions: corridor room, chord frame, plan = tracked or M)
  python scripts/evalmore_bank.py build --kind cosbal --specs cosbal_scenes.jsonl --plans <EM>/cosbal/plans ...

Then collision -> resets -> goal-seed cache as hpc/cos_bank.sbatch (hpc/evalmore_bank.sbatch does all of it).
Starts: <scene_id>_<k>.npz (k = 0, 1) with qpos[0] the start state in the runtime frame. proc/tb: the CAT default standing
pose (cat_ppo.envs.g1.constants.DEFAULT_QPOS) at the scene start, yaw jittered by +-0.10 rad and xy by +-0.03 m per k
(seeded by the scene id); cosbal: the plan's first frame for both k (as C4).
"""
from __future__ import annotations

import argparse, copy, hashlib, json, math, os, random, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import cat_mjlab  # noqa: F401,E402

ZCAP = 2.0
# COS family ranges (verified scenes, G1 scale) and Neon's Param-120 ranges (docs/cos_eval_more_scenes.md, set inventory)
# cat_ppo.envs.g1.constants.DEFAULT_QPOS (copied: importing cat_ppo.envs.g1 pulls in the JAX training envs)
DEFAULT_QPOS = [0, 0, 0.8, 1, 0, 0, 0, -0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0,
                0.2, 0.3, 0, 1.28, 0, 0, 0, 0.2, -0.3, 0, 1.28, 0, 0, 0]
ARCH = ("duck_bar", "hurdle", "slit", "hand_counter", "crawl_tunnel")


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def proc_specs(a):
    out = []
    for arch in ARCH:
        for i in range(a.per_archetype):
            r = random.Random(_seed(a.seed, arch, i))
            Lg = r.uniform(2.2, 2.6); gy = r.uniform(-0.15, 0.15); wh = r.uniform(0.9, 1.3)
            xo = r.uniform(1.0, 1.4); yaw = r.uniform(-0.2, 0.2); span = wh + 0.45       # full-width parts overrun the walls
            boxes, p = [], {}
            # ranges: union of the COS family p5..p95 and Gemini Neon's Param-120 ranges (eval plan 1.1); hurdles 0.15..0.35 m
            if arch == "duck_bar":            # COS duck bar bottom 1.20..1.40 m; Neon 0.95..1.20 m
                b = r.uniform(0.95, 1.40); th = r.uniform(0.15, 0.50); d = r.uniform(0.10, 0.40)
                boxes.append(dict(role="obstacle", kind="bar", center=[xo, 0., min(b + th, ZCAP) / 2 + b / 2],
                                  half=[d / 2, span, (min(b + th, ZCAP) - b) / 2], yaw=yaw)); p = dict(bottom=b, depth=d)
            elif arch == "hurdle":            # COS high_step top 0.12..0.33 (depth 0.03..0.28); Neon 0.22..0.36; user: 0.15..0.35
                t = r.uniform(0.15, 0.35); d = r.uniform(0.05, 0.28)
                boxes.append(dict(role="obstacle", kind="step", center=[xo, 0., t / 2], half=[d / 2, span, t / 2], yaw=yaw))
                p = dict(top=t, depth=d)
            elif arch == "slit":              # COS sideways gap p5..p50 0.58..1.06 m (arms_in 0.61..0.86); Neon 0.44..0.56
                g = r.uniform(0.44, 1.06); yc = r.uniform(-0.15, 0.15); d = r.uniform(0.10, 0.50)
                for sgn in (-1, 1):
                    inner = yc + sgn * g / 2; outer = sgn * span
                    boxes.append(dict(role="obstacle", kind="wall_part", center=[xo, (inner + outer) / 2, ZCAP / 2],
                                      half=[d / 2, abs(outer - inner) / 2, ZCAP / 2], yaw=yaw))
                p = dict(gap=g, offset=yc, depth=d)
            elif arch == "hand_counter":      # COS arms_raised counter top 0.62..0.93, gap 0.70..0.95; Neon z 0.85..1.15, w 0.55..0.70
                h = r.uniform(0.62, 1.15); g = r.uniform(0.55, 0.95); yc = r.uniform(-0.15, 0.15); d = r.uniform(0.5, 1.2)
                for sgn in (-1, 1):
                    inner = yc + sgn * g / 2; outer = sgn * span
                    boxes.append(dict(role="obstacle", kind="counter", center=[xo, (inner + outer) / 2, h / 2],
                                      half=[d / 2, abs(outer - inner) / 2, h / 2], yaw=yaw))
                p = dict(top=h, gap=g, offset=yc, depth=d)
            else:                             # crawl tunnel: COS bottom 0.75..1.02, Neon 0.65..0.85 x 0.8..1.4 m (FLAGGED: no hand/knee support)
                c = r.uniform(0.65, 1.02); ln = r.uniform(0.6, 1.4)
                boxes.append(dict(role="obstacle", kind="ceiling", center=[xo, 0., (c + ZCAP) / 2],
                                  half=[ln / 2, span, (ZCAP - c) / 2], yaw=yaw)); p = dict(bottom=c, length=ln)
            out.append(dict(name=f"proc-{arch}-{i:02d}", archetype=arch, flagged=arch == "crawl_tunnel", params=p,
                            boxes=boxes, goal=[Lg, gy], room=[-1.0, -wh, Lg + 1.0, wh]))
    with open(a.out, "w") as f:
        for s in out:
            f.write(json.dumps(s) + "\n")
    print(len(out), "procedural specs ->", a.out)


def cos_select(a):
    """COS-balanced held-out set: test-split takes (sha1(take) % 100 < 10, as e5_sets.py / cos_splits), the test-200 rules
    (verified, SONIC-tracked and clear, chord <= 2.5 m), not in test-200; scenes not in test-B first; distinct windows,
    at most --per-take per take and --per-family per family (seeded shuffle)."""
    import collections
    from cos_splits import take_of
    takes = json.load(open(Path(a.splits) / "take_split.json"))
    t200 = {json.loads(l)["scene"] for l in open(Path(a.splits) / "test200.jsonl") if l.strip()}
    tB = {json.loads(l)["scene"] for l in open(a.testb) if l.strip()} if a.testb else set()
    pool = collections.defaultdict(list)
    for folder in json.load(open(a.manifest))["scene_folders"]:
        for l in open(Path(folder) / "scenes.jsonl"):
            s = json.loads(l)
            if takes.get(take_of(s["clip"])) != "test" or s["scene"] in t200 or not s.get("verified"):
                continue
            if not (s.get("tracked") and s.get("tracked_clear") is not None and s["tracked_clear"] >= 0.0):
                continue
            if s["chord"]["length"] > 2.5:
                continue
            pool[s["family"]].append(dict(scene=s["scene"], window=s["window"], take=take_of(s["clip"]), family=s["family"],
                                          source=s["source"], folder=folder, in_testB=s["scene"] in tB))
    rng = random.Random(a.seed); out = []; report = {}
    for f in sorted(pool):
        c = sorted(pool[f], key=lambda x: x["scene"]); rng.shuffle(c); c.sort(key=lambda x: x["in_testB"])
        wins, per_take, got = set(), collections.Counter(), []
        for x in c:
            if x["window"] in wins or per_take[x["take"]] >= a.per_take:
                continue
            got.append(x); wins.add(x["window"]); per_take[x["take"]] += 1
            if len(got) >= a.per_family:
                break
        out += got
        report[f] = dict(pool=len(c), pool_takes=len({x["take"] for x in c}), selected=len(got),
                         takes=len({x["take"] for x in got}), in_testB=sum(x["in_testB"] for x in got))
    with open(a.out, "w") as fo:
        for x in out:
            fo.write(json.dumps(x) + "\n")
    print(json.dumps(dict(total=len(out), families=report), indent=1))


def proc_scene_dict(s):
    from cat_ppo.furniture.scenes import SCHEMA, _box, _digest
    lo = np.array(s["room"][:2]); hi = np.array(s["room"][2:])
    shift = -lo; dims = [float(hi[0] - lo[0]), float(hi[1] - lo[1]), ZCAP]
    boxes = [dict(name=f"{b['kind']}_{i}", center=[b["center"][0] + shift[0], b["center"][1] + shift[1], b["center"][2]],
                  half_size=list(b["half"]), yaw=float(b["yaw"]), category="generic", proc_role=b["kind"])
             for i, b in enumerate(s["boxes"])]
    x, y, z = dims
    boxes += [_box("wall_west", [0, y / 2, z / 2], [.06, y / 2, z / 2], "wall"),
              _box("wall_east", [x, y / 2, z / 2], [.06, y / 2, z / 2], "wall"),
              _box("wall_south", [x / 2, 0, z / 2], [x / 2, .06, z / 2], "wall"),
              _box("wall_north", [x / 2, y, z / 2], [x / 2, .06, z / 2], "wall")]
    start = [float(shift[0]), float(shift[1]), 0.]; g = [s["goal"][0] + shift[0], s["goal"][1] + shift[1]]
    digest = _digest(dict(boxes=boxes, room_dimensions=dims))
    return dict(schema=SCHEMA, scene_id=f"{s['name']}-{digest[:10]}", family="generic_clutter", split="test",
                units="metres", coordinate_system="right-handed-z-up", boxes=boxes, room_dimensions=dims,
                geometry_hash=digest, start=start, goal=g, route=[start[:2], g], time_budget=20.,
                bottlenecks=[], counts=dict(tables=0, chairs=0, generic_objects=len(boxes), primitive_boxes=len(boxes),
                                            bottlenecks=0),
                feasibility=dict(method="procedural from COS family ranges; not certified", root_route_validated=False),
                proc=dict(name=s["name"], archetype=s["archetype"], flagged=s["flagged"], params=s["params"])), shift


def _cat_record(scene, shift, output, source_extra):
    """cos_bank.write_case's tail: fields, packing, runtime frame = scene frame - shift (start at the origin), CAT x-plane."""
    from cat_mjlab.packing.field_packing import pack_direction
    from cat_ppo.furniture.generalist_fields import _field_records, make_clutter_fields, sha256
    relative = Path("scenes") / scene["scene_id"]; directory = output / relative
    record = make_clutter_fields(scene, directory)
    for name in ("bf", "gf"):
        codes, valid = pack_direction(np.load(directory / f"{name}.npy"))
        np.save(directory / f"{name}.npy", codes); np.save(directory / f"{name}_valid.npy", valid)
    sh = np.array([shift[0], shift[1], 0.])
    spec = json.loads((directory / "scene.json").read_text())
    for box in spec["boxes"]:
        box["center"] = (np.asarray(box["center"]) - sh).tolist()
    spec["start"] = [0., 0., 0.]; spec["goal"] = (np.asarray(spec["goal"]) - sh[:2]).tolist()
    spec["route"] = (np.asarray(spec["route"]) - sh[:2]).tolist(); spec["runtime_shift_m"] = (-sh).tolist()
    (directory / "scene.json").write_text(json.dumps(spec, indent=2) + "\n")
    record.update(family="procedural_cat", task_kind="cat", reset_mode="cat", crossed_mode="x_plane",
                  sampling_group="procedural_cat", episode_length=1000, reset_xy_scale=[1., 1.],
                  start=[0., 0., .8], goal=(np.asarray(record["goal"]) - sh).tolist(),
                  origin=(np.asarray(record["origin"]) - sh).tolist())
    source = dict(record["source"], **source_extra)
    (directory / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    source["metadata_sha256"] = sha256(directory / "source.json")
    record.update(path=str(relative), source=source, fields=_field_records(directory),
                  scene_sha256=sha256(directory / "scene.json"))
    return record


def _standing_starts(sid, xy, yaw, starts):
    for k in (0, 1):
        r = random.Random(_seed("start", sid, k))
        q = np.asarray(DEFAULT_QPOS, np.float64).copy()
        th = yaw + r.uniform(-0.10, 0.10)
        q[0] = xy[0] + r.uniform(-0.03, 0.03); q[1] = xy[1] + r.uniform(-0.03, 0.03)
        q[3:7] = [math.cos(th / 2), 0., 0., math.sin(th / 2)]
        np.savez_compressed(Path(starts) / f"{sid}_{k}.npz", qpos=q[None].astype(np.float32))


def case_proc(job):
    s, output, starts = job
    scene, shift = proc_scene_dict(s)
    rec = _cat_record(scene, shift, output, dict(kind="evalmore-procedural", proc=scene["proc"], flat_balance="evalmore"))
    _standing_starts(scene["scene_id"], (0., 0.), 0., starts)
    return rec


def case_tb(job):
    """Re-generate one table-band scene's fields from its scene.json; the original manifest record is kept and the regenerated
    field files must hash to its recorded sha256 (else the scene is reported, not used)."""
    from cat_mjlab.packing.field_packing import pack_direction, pack_scalar
    from cat_ppo.furniture.generalist_fields import make_clutter_fields, sha256
    rec, spec_dir, output, starts = job
    spec = json.loads((Path(spec_dir) / rec["scene_id"] / "scene.json").read_text())
    scene = {k: v for k, v in spec.items() if k != "cat_field_generation"}
    directory = output / rec["path"]
    make_clutter_fields(scene, directory)
    for name in ("bf", "gf"):
        codes, valid = pack_direction(np.load(directory / f"{name}.npy"))
        np.save(directory / f"{name}.npy", codes); np.save(directory / f"{name}_valid.npy", valid)
    np.save(directory / "sdf.npy", pack_scalar(np.load(directory / "sdf.npy")))     # packed bank: float16 distances
    # scene.json / source.json exactly as the original bank (their hashes are in the record)
    shutil.copy2(Path(spec_dir) / rec["scene_id"] / "scene.json", directory / "scene.json")
    if (Path(spec_dir) / rec["scene_id"] / "source.json").exists():
        shutil.copy2(Path(spec_dir) / rec["scene_id"] / "source.json", directory / "source.json")
    for f in ("obs.npy",):
        (directory / f).unlink(missing_ok=True)
    bad = [n for n, f in rec["fields"].items() if sha256(directory / f["file"]) != f["sha256"]]
    bad += ["scene.json"] if sha256(directory / "scene.json") != rec["scene_sha256"] else []
    if bad:
        raise ValueError(f"regenerated files differ from the original bank: {bad}")
    st = spec["start"]
    _standing_starts(rec["scene_id"], st[:2], st[2], starts)
    return rec


def case_cos(job):
    from cos_bank import write_case
    c, output, plans, starts = job
    rec = write_case((c, output, plans))
    q = np.load(Path(plans) / f"{rec['scene_id']}.npz")["qpos"][:1]
    for k in (0, 1):
        np.savez_compressed(Path(starts) / f"{rec['scene_id']}_{k}.npz", qpos=q)
    return rec


def build(a):
    from cat_ppo.furniture.generalist_fields import _json_hash, load_generalist_manifest, scene_directory, sha256
    base_path = Path(a.base_manifest).resolve(); output = Path(a.output).resolve()
    base = load_generalist_manifest(base_path, verify_files=False)
    base_ids = {r["scene_id"] for r in base["scenes"]}
    output.mkdir(parents=True, exist_ok=False); Path(a.starts).mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in open(a.specs) if l.strip()]
    extra_ids = []                       # scenes of the set that already are in the base bank (no new record)
    if a.kind == "tb":
        extra_ids = [r["scene_id"] for r in items if r["scene_id"] in base_ids]
        for sid in extra_ids:            # their starts (standing at the spec start)
            rec = next(r for r in items if r["scene_id"] == sid)
            spec = json.loads((Path(a.spec_dir) / sid / "scene.json").read_text())
            _standing_starts(sid, spec["start"][:2], spec["start"][2], a.starts)
        items = [r for r in items if r["scene_id"] not in base_ids]
        jobs, fn = [(r, a.spec_dir, output, a.starts) for r in items], case_tb
    elif a.kind == "proc":
        jobs, fn = [(s, output, a.starts) for s in items], case_proc
    else:
        jobs, fn = [(c, output, a.plans, a.starts) for c in items], case_cos
    records, failed = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for it, fut in zip(items, [ex.submit(fn, j) for j in jobs]):
            try:
                records.append(fut.result()); print(records[-1]["scene_id"], flush=True)
            except Exception as e:
                failed.append(dict(item=it.get("scene_id") or it.get("name") or it.get("scene"), error=str(e)[:300]))
                print("FAIL", failed[-1], flush=True)
    for record in base["scenes"]:        # base scenes the harness may sample: hardlinked as cos_bank does
        source = record["source"]
        if source.get("hand_contrast") or source.get("flat_balance") or record["scene_id"] in extra_ids:
            parent = scene_directory(base, base_path, record); destination = output / record["path"]
            destination.mkdir(parents=True, exist_ok=True)
            for file in parent.iterdir():
                if (destination / file.name).exists():
                    continue
                try:
                    os.link(file, destination / file.name)
                except OSError:
                    shutil.copy2(file, destination / file.name)
    fragment = output / "addition.json"
    fragment.write_text(json.dumps(dict(kind=f"evalmore-{a.kind}", scenes=records, failed=failed), indent=1) + "\n")
    marker = dict(base["flat_balance"], schema="cat-extended-balance-v1",
                  parent=dict(manifest=str(base_path), sha256=sha256(base_path)),
                  additions=[dict(kind=f"evalmore-{a.kind}", manifest=str(fragment), sha256=sha256(fragment), count=len(records))])
    manifest = dict(base, scenes=base["scenes"] + records, scene_count=base["scene_count"] + len(records),
                    flat_balance=marker, fields_bytes=base["fields_bytes"] +
                    sum(f["size_bytes"] for r in records for f in r["fields"].values()))
    manifest.pop("manifest_sha256"); manifest["manifest_sha256"] = _json_hash(manifest)
    pending = output / "manifest.pending.json"
    pending.write_text(json.dumps(manifest, indent=1) + "\n")
    load_generalist_manifest(pending, verify_files=False)
    pending.replace(output / "manifest.json")
    (output / "scene_ids.txt").write_text("\n".join([r["scene_id"] for r in records] + extra_ids) + "\n")
    print(f"BUILT {len(records)} new + {len(extra_ids)} base scenes, {len(failed)} failed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=("proc-specs", "cos-select", "build"))
    p.add_argument("--kind", choices=("proc", "tb", "cosbal")); p.add_argument("--specs"); p.add_argument("--spec-dir")
    p.add_argument("--per-archetype", type=int, default=24); p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--out"); p.add_argument("--base-manifest"); p.add_argument("--output"); p.add_argument("--starts")
    p.add_argument("--plans"); p.add_argument("--workers", type=int, default=8)
    p.add_argument("--manifest"); p.add_argument("--splits"); p.add_argument("--testb"); p.add_argument("--per-take", type=int, default=2)
    p.add_argument("--per-family", type=int, default=40)
    a = p.parse_args(); dict(**{"proc-specs": proc_specs, "cos-select": cos_select, "build": build})[a.mode](a)
