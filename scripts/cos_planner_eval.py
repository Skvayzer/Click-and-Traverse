#!/usr/bin/env python3
"""C2 kinematic evaluation of planners on held-out COS situations (exact geometry) and benchmark situations (grid).

  python scripts/cos_planner_eval.py --cos-data /l/.../cos/planner_data_v1 --bench-data /l/.../wbp/planner_v1/all \
      --checkpoint NAME=PATH [--checkpoint NAME2=PATH2] --out DIR --device cuda:0 \
      [--goal-mode ref|chord] [--scenes-manifest OTHER/manifest.json]

Per situation: K = 4 scene-conditioned samples (goal = the reference chunk end), chosen = best grid score
(planner_eval.best_of). COS: exact 35-primitive proxy vs the scene's boxes (synth.Body.sep) over the 20 keyframes
and their midpoints (plus the start pose) -> collision if clearance < 0. Benchmarks: grid-sphere collision-free (tol 1 cm).
Same situations and generator seed for every checkpoint; paired bootstrap of the differences (situations resampled
by scene).

E1 options (defaults reproduce the C2 protocol):
  --goal-mode chord   the goal is the point on the scene's straight start->goal chord (chord frame: y = 0) at the
                      reference chunk end's chord progress x_end, expressed in the chunk frame; its heading is the chord
                      direction; speed = straight-line distance to that point / 2 s (the goal formula of planner/data.py).
                      No lateral, height or torso-yaw information of the human route is left in the goal.
  --goal-mode chord_keep  (post-hoc sensitivity) the same chord point with heading change 0 (keep the current heading).
  --scenes-manifest   evaluate the same situations (start state, reference chunk) in another arm's scenes of the same
                      scene names (e.g. the nocf / ws counterparts): boxes and the SDF grid are taken from that scene
                      set (grid recomputed exactly as scripts/cos_planner_data.py builds it). Situations without a
                      counterpart scene are dropped.
  Every set: situations whose start pose already penetrates the scene's boxes are dropped (a no-op on COS test).
  Paired bootstrap CIs are reported for every checkpoint pair and metric, and per family for the chosen-chunk collision.
"""
import argparse, collections, itertools, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import cat_mjlab  # noqa: E402,F401  (installs CAT_PATH_MAP before the data manifests and scene files are read)
FAMS = ("duck", "crawl", "high_step", "sideways", "arms_in", "arms_tucked", "arms_raised", "detour", "multi", "open")


def boxes_local(boxes, origin, yaw):
    c, s = math.cos(yaw), math.sin(yaw); out = []
    for b in boxes:
        p = np.asarray(b["center"], float); dx, dy = p[0] - origin[0], p[1] - origin[1]
        out.append(dict(b, center=[c * dx + s * dy, -s * dx + c * dy, p[2]], yaw=float(b.get("yaw", 0.)) - yaw))
    return out


def boot(diff, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(groups); idx = {g: np.nonzero(groups == g)[0] for g in ug}
    ms = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug)); ii = np.concatenate([idx[g] for g in pick]); ms.append(diff[ii].mean())
    return [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]


def chord_goals(goal, pose, keep_heading=False):
    """Chord goals [n, 5] from chunk-end goals [n, 5] and chunk frames pose [n, 3] (scene x, y, heading; the scene
    frame is the window's chord frame: start pelvis at the origin, final pelvis on +x). keep_heading (post-hoc mode
    chord_keep): same point, but no heading change requested (dyaw = 0) instead of the chord direction."""
    goal = np.asarray(goal, np.float64); pose = np.asarray(pose, np.float64)
    ox, oy, yaw = pose[:, 0], pose[:, 1], pose[:, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    x_end = ox + c * goal[:, 0] - s * goal[:, 1]                    # reference chunk end, chord-frame x (progress)
    dx, dy = x_end - ox, -oy                                         # chord point (x_end, 0) relative to the origin
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    dyaw = np.arctan2(np.sin(-yaw), np.cos(-yaw))                    # chord direction (yaw 0) in the chunk frame
    if keep_heading:
        dyaw = np.zeros_like(dyaw)
    speed = np.hypot(lx, ly) / 2.0
    return np.stack((lx, ly, np.sin(dyaw), np.cos(dyaw), speed), 1).astype(np.float32)


def scene_boxes(folders, ids):
    boxes = {}
    for folder in folders:
        for l in open(Path(folder) / "scenes.jsonl"):
            s = json.loads(l)
            if s["scene"] in ids and s.get("verified", True):
                boxes[s["scene"]] = s["boxes"]
    return boxes


def grids_for(boxes_list, pose):
    """uint8 grids [n, 40, 32, 36] of box sets in chunk frames pose [n, 3] (as scripts/cos_planner_data.py)."""
    import torch
    from cat_mjlab.planner.grid import cell_centres, quantize, to_world
    from cos_planner_data import box_sdf
    local = cell_centres().reshape(-1, 3)
    out = []
    for bl, p in zip(boxes_list, pose):
        pt = torch.as_tensor(np.asarray(p, np.float32))
        w = to_world(local[None], pt[None, :2], pt[None, 2])[0].numpy()
        out.append(quantize(torch.as_tensor(box_sdf(w.astype(np.float64), bl), dtype=torch.float32)).reshape(40, 32, 36))
    return np.stack([g.numpy() for g in out])


def catmull_rom(key, up=5):
    """Uniform Catmull-Rom through keyframes key [..., F, D] (0.1 s apart) -> [..., (F-1)*up + 1, D]; end tangents
    one-sided (the closed loop's 50 Hz upsampling of a 10 Hz chunk with the start pose prepended)."""
    import torch
    k = key
    m = torch.cat((k[..., 1:2, :] - k[..., 0:1, :], 0.5 * (k[..., 2:, :] - k[..., :-2, :]), k[..., -1:, :] - k[..., -2:-1, :]), -2)
    u = torch.arange(up, dtype=k.dtype) / up
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    p0, p1, m0, m1 = k[..., :-1, None, :], k[..., 1:, None, :], m[..., :-1, None, :], m[..., 1:, None, :]
    seg = h00[:, None] * p0 + h10[:, None] * m0 + h01[:, None] * p1 + h11[:, None] * m1      # [..., F-1, up, D]
    out = seg.reshape(*k.shape[:-2], -1, k.shape[-1])
    return torch.cat((out, k[..., -1:, :]), -2)


def natural_metrics(state, chunk, boxes_l, family, clear=None):
    """S3 natural-motion metrics of one chunk [1, H, 35] from start state [1, 67] (chunk frame, boxes in it)."""
    import torch
    import cos_v3
    from cat_mjlab.planner.aux_losses import start_features
    from cat_mjlab.planner.data import chunk_qpos
    pose0, _ = start_features(state.float())
    key = torch.cat((pose0[:, None], chunk.float()), 1)                       # [1, 21, 35]
    M = chunk_qpos(catmull_rom(key))[0].numpy().astype(np.float64)              # [101, 36] at 50 Hz
    g = cos_v3.motion_gates(M)
    arm = cos_v3.arm_gate(M, boxes_l)
    jq = M[:, 7 + 15:]
    jerk = np.abs(np.diff(jq, 3, axis=0)).mean() / 0.02 ** 3 if len(jq) > 3 else 0.0
    up = bool(M[:, 2].min() >= 0.55 and (np.abs(chunk[0, :, 4].numpy()) < 0.64).all() and (np.abs(chunk[0, :, 5].numpy()) < 0.64).all())
    out = dict(plan_skate=g["skate"], plan_selfpen_excess=g["selfpen_excess_max"],
               plan_selfpen=float(g["selfpen_excess_max"] > cos_v3.GATE["selfpen_excess"] and g["selfpen_run"] >= cos_v3.GATE["selfpen_frames"]),
               plan_arm_free_raise=float(arm >= cos_v3.GATE["arm_frames"]), plan_jerk_arm=float(jerk), plan_upright=float(up))
    if family == "high_step":
        free = clear >= 0 if clear is not None else True
        out["plan_upright_free_high_step"] = float(up and free)
    else:
        out["plan_upright_free_high_step"] = float("nan")
    return out


def natural_block(c, mask, fam):
    d = dict(plan_skate_median=round(float(np.median(c["plan_skate"][mask])), 4),
             plan_skate_p90=round(float(np.percentile(c["plan_skate"][mask], 90)), 4),
             plan_selfpen_share=round(float(c["plan_selfpen"][mask].mean()), 4),
             plan_arm_free_raise_share=round(float(c["plan_arm_free_raise"][mask].mean()), 4),
             plan_jerk_arm_median=round(float(np.median(c["plan_jerk_arm"][mask])), 1),
             plan_upright_share=round(float(c["plan_upright"][mask].mean()), 4))
    hs = c["plan_upright_free_high_step"][mask]
    hs = hs[~np.isnan(hs)]
    if len(hs):
        d["plan_upright_free_high_step"] = round(float(hs.mean()), 4); d["n_high_step"] = int(len(hs))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cos-data", required=True); ap.add_argument("--bench-data")
    ap.add_argument("--checkpoint", action="append", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--n-cos", type=int, default=2000)
    ap.add_argument("--n-bench", type=int, default=1000); ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--ode-steps", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--goal-mode", choices=("ref", "chord", "chord_keep"), default="ref")
    ap.add_argument("--scenes-manifest", help="take boxes and grids from this scene set (same scene names)")
    ap.add_argument("--check-grid", action="store_true", help="report recomputed-vs-stored grid difference")
    ap.add_argument("--cos-splits", default="cos_test",
                    help="comma list of planner-data splits to evaluate (S3 rare-family gate: 'cos_test,test' = test + val takes)")
    ap.add_argument("--natural", action="store_true",
                    help="natural-motion S3 gates on the chosen chunk, Catmull-Rom upsampled to 50 Hz from the start pose: "
                         "planned skate (m/s, height-weighted, cos_v3.motion_gates), self-penetration (calibrated excess > "
                         "1.5 cm for >= 3 frames), free-space arm raise (cos_v3.arm_gate >= 15 frames), upright open-loop "
                         "free on high_step; plus the same metrics of the data chunk as a reference row 'data'")
    a = ap.parse_args()
    import torch, mujoco
    from cat_mjlab.cos.synth import Body
    from cat_mjlab.exact_geometry import ExactGeometry, interpolate_frames
    from cat_mjlab.model import assemble_training_xml
    from cat_mjlab.planner.data import chunk_qpos, load_split, state_qpos
    from cat_mjlab.planner.metrics import ChunkScorer, diversity
    from cat_mjlab.planner.model import FlowPlanner, Normalizer, cond_state, sample
    from planner_eval import best_of
    from planner_train import held_out_halves
    t_start = time.time()
    dev = torch.device(a.device); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    G = ExactGeometry(); scorer = ChunkScorer(mujoco.MjModel.from_xml_string(assemble_training_xml()), dev)
    rng = np.random.default_rng(a.seed)
    # ---- COS situations (stratified by family)
    parts = [load_split(a.cos_data, sp) for sp in a.cos_splits.split(",")]
    keys = set.intersection(*[set(p_) for p_ in parts])
    cos = {k: np.concatenate([p_[k] for p_ in parts]) for k in keys}
    cos_split_tag = np.concatenate([np.full(len(p_["state"]), i) for i, p_ in enumerate(parts)])
    fam = cos["meta"][:, 1].astype(int) - 100
    per = a.n_cos // len(FAMS); pick = []
    for f in range(len(FAMS)):
        ii = np.nonzero(fam == f)[0]; pick += rng.choice(ii, min(per, len(ii)), replace=False).tolist()
    rest = np.setdiff1d(np.arange(len(fam)), pick)
    pick += rng.choice(rest, max(0, min(a.n_cos - len(pick), len(rest))), replace=False).tolist()
    pick = np.sort(np.array(pick)); cos = {k: v[pick] for k, v in cos.items()}; fam = fam[pick]
    split_tag = cos_split_tag[pick]
    index = json.load(open(Path(a.cos_data) / "scene_index.json"))
    scene_of = [index[int(sid) - 1_000_000]["scene"] for sid in cos["meta"][:, 0]]
    info = dict(goal_mode=a.goal_mode, scenes_manifest=a.scenes_manifest, picked=len(pick))
    if a.scenes_manifest:
        folders = json.load(open(a.scenes_manifest))["scene_folders"]
    else:
        need = collections.defaultdict(set)
        for sid in np.unique(cos["meta"][:, 0]):
            r = index[int(sid) - 1_000_000]; need[r["folder"]].add(r["scene"])
        folders = list(need)
    boxes = scene_boxes(folders, set(scene_of))
    keep = np.array([s in boxes for s in scene_of])
    info["dropped_no_scene"] = int((~keep).sum())
    # start-pose clearance against the evaluated boxes (a collision before the plan starts is not the planner's)
    q0_all = state_qpos(torch.as_tensor(cos["state"])).numpy()
    start_clear = np.full(len(scene_of), np.nan)
    for k in np.nonzero(keep)[0]:
        bl = boxes_local(boxes[scene_of[k]], cos["pose"][k][:2], float(cos["pose"][k][2]))
        start_clear[k] = float(Body(G, q0_all[k][None].astype(np.float64)).sep(bl)[0].min())
    info["dropped_start_collision"] = int((keep & (start_clear < 0)).sum())
    keep &= ~(start_clear < 0)
    sel = np.nonzero(keep)[0]
    cos = {k: v[sel] for k, v in cos.items()}; fam = fam[sel]; scene_of = [scene_of[k] for k in sel]
    if a.scenes_manifest:
        t = time.time()
        new = grids_for([boxes[s] for s in scene_of], cos["pose"])
        if a.check_grid:
            dg = np.abs(new.astype(int) - cos["grid"].astype(int))
            info["grid_check"] = dict(max_abs=int(dg.max()), mean_abs=float(dg.mean()), frac_diff=float((dg > 0).mean()))
        cos["grid"] = new
        info["grid_seconds"] = round(time.time() - t, 1)
    if a.goal_mode in ("chord", "chord_keep"):
        info["ref_goal_mean_abs_y"] = float(np.abs(cos["goal"][:, 1]).mean())
        cos["goal"] = chord_goals(cos["goal"], cos["pose"], keep_heading=a.goal_mode == "chord_keep")
        info["chord_goal_mean_abs_y"] = float(np.abs(cos["goal"][:, 1]).mean())
    info["n_cos"] = len(sel); info["world1_share"] = float((cos["meta"][:, 2] == 1).mean())
    print(json.dumps(info), flush=True)
    sets = {"cos": cos}
    if a.bench_data:
        held = load_split(a.bench_data, "test")
        _, tm = held_out_halves(held["meta"], 0)
        ii = np.nonzero(tm)[0]; ii = np.sort(rng.choice(ii, min(a.n_bench, len(ii)), replace=False))
        sets["bench"] = {k: v[ii] for k, v in held.items()}
    res = {}; per_sit = {}
    hands = G.hand_shapes.tolist()
    t_frames = np.arange(0, 2.0001, 0.05)
    if a.natural:
        import cos_v3
        cos_v3._init()
    specs = list(a.checkpoint) + (["data=__data__"] if a.natural else [])
    for spec in specs:
        name, path = spec.split("=", 1)
        if path == "__data__":                       # reference row: the data chunk itself (natural metrics only)
            recs = collections.defaultdict(list)
            D = sets["cos"]
            for k in range(len(D["state"])):
                st0 = torch.as_tensor(D["state"][k:k + 1]); xs = torch.as_tensor(D["chunk"][k:k + 1])
                bl = boxes_local(boxes[scene_of[k]], D["pose"][k][:2], float(D["pose"][k][2]))
                for kk, v in natural_metrics(st0, xs, bl, FAMS[fam[k]]).items():
                    recs[kk].append(np.array([v]))
            per_sit[name] = {"cos": {k: np.concatenate(v) for k, v in recs.items()}}
            continue
        t = time.time()
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = FlowPlanner(**ck["config"]).to(dev).eval(); model.load_state_dict(ck["model"])
        n_hist = int(ck["config"].get("hist", 0))
        norm = Normalizer(np.zeros((2, 67)), np.zeros((2, 5)), np.zeros((2, 20, 35))).to(dev); norm.load_state_dict(ck["norm"])
        g = torch.Generator(device=dev).manual_seed(a.seed)
        R = {}
        for setname, D in sets.items():
            n = len(D["state"]); recs = collections.defaultdict(list)
            for s0 in range(0, n, a.batch):
                b = {k: torch.as_tensor(np.ascontiguousarray(v[s0:s0 + a.batch]), device=dev) for k, v in D.items()}
                with torch.no_grad():
                    st, gl = cond_state(norm, b["state"], b.get("hist"), b.get("hist_ok"), n_hist), norm.norm("goal", b["goal"])
                    xs = norm.denorm("chunk", sample(model, st, gl, b["grid"], use_scene=True, samples=a.samples,
                                                     steps=a.ode_steps, generator=g))
                    sc = scorer.score(xs, b["grid"], b["goal"])
                    ch = best_of(sc)
                recs["grid_free_chosen"].append((sc["min_clear"][torch.arange(len(ch)), ch] >= -0.01).cpu().numpy())
                recs["grid_free_single"].append((sc["min_clear"][:, 0] >= -0.01).cpu().numpy())
                recs["goal_err"].append(sc["goal_err"][torch.arange(len(ch)), ch].cpu().numpy())
                recs["diversity"].append(diversity(xs).cpu().numpy())
                if setname == "cos":
                    q = chunk_qpos(xs).cpu().numpy(); q0 = state_qpos(b["state"]).cpu().numpy()
                    chn = ch.cpu().numpy()
                    for j in range(len(q)):
                        k = s0 + j; pose = D["pose"][k]
                        bl = boxes_local(boxes[scene_of[k]], pose[:2], float(pose[2]))
                        m = q.shape[1]
                        # all K samples in one Body (per-frame values are independent of the batching)
                        seq = np.concatenate([interpolate_frames(np.concatenate((q0[j][None], q[j, i]), 0).astype(np.float64),
                                                                 t_frames, dt=0.1) for i in range(m)], 0)
                        body = Body(G, seq); nf = len(t_frames)
                        clr = body.sep(bl)[0].reshape(m, nf, -1).min((1, 2))
                        recs["exact_clear_chosen"].append(np.array([clr[chn[j]]]))
                        recs["exact_clear_single"].append(np.array([clr[0]]))
                        recs["exact_any_free"].append(np.array([clr.max() >= 0]))
                        if hands:
                            hcl = body.sep(bl, shapes=hands)[0].reshape(m, nf, -1).min((1, 2))
                            recs["exact_hand_clear_chosen"].append(np.array([hcl[chn[j]]]))
                        if a.natural:
                            nm_ = natural_metrics(b["state"][j:j + 1].cpu(), xs[j:j + 1, chn[j]].cpu(), bl, FAMS[fam[k]],
                                                  clear=float(clr[chn[j]]))
                            for kk, v in nm_.items():
                                recs[kk].append(np.array([v]))
            R[setname] = {k: np.concatenate(v) for k, v in recs.items()}
        per_sit[name] = R
        print(name, "done", f"{time.time() - t:.0f}s", flush=True)
    # summaries
    summ = {"info": info}
    for name, R in per_sit.items():
        S = {}
        c = R["cos"]
        def block(mask):
            from cos_splits import take_of
            wins = {scene_of[k].rsplit("__", 1)[0] for k in np.nonzero(mask)[0]}
            tks = {take_of(w.rsplit("__", 1)[0]) for w in wins}
            d = dict(n=int(mask.sum()), n_windows=len(wins), n_takes=len(tks), anecdotal=len(tks) <= 3)
            if "plan_skate" in c:
                d.update(natural_block(c, mask, fam))
            if "exact_clear_chosen" not in c:
                return d
            d.update(
                     exact_collision_chosen=round(float((c["exact_clear_chosen"][mask] < 0).mean()), 4),
                     exact_collision_single=round(float((c["exact_clear_single"][mask] < 0).mean()), 4),
                     exact_any_of_k_free=round(float(c["exact_any_free"][mask].mean()), 4),
                     grid_free_chosen=round(float(c["grid_free_chosen"][mask].mean()), 4),
                     goal_err_m=round(float(c["goal_err"][mask].mean()), 4),
                     diversity_m=round(float(c["diversity"][mask].mean()), 4))
            if "exact_hand_clear_chosen" in c:
                d["exact_hand_collision_chosen"] = round(float((c["exact_hand_clear_chosen"][mask] < 0).mean()), 4)
                d["median_hand_clear_m"] = round(float(np.median(c["exact_hand_clear_chosen"][mask])), 4)
            return d
        S["cos_all"] = block(np.ones(len(fam), bool))
        for f in range(len(FAMS)):
            if (fam == f).any():
                S[f"cos_{FAMS[f]}"] = block(fam == f)
        if "bench" in R:
            bb = R["bench"]
            S["bench"] = dict(n=len(bb["grid_free_chosen"]), grid_free_chosen=round(float(bb["grid_free_chosen"].mean()), 4),
                              grid_free_single=round(float(bb["grid_free_single"].mean()), 4),
                              goal_err_m=round(float(bb["goal_err"].mean()), 4), diversity_m=round(float(bb["diversity"].mean()), 4))
        summ[name] = S
    names = [n for n in per_sit if n != "data"]
    groups = cos["meta"][:, 0]
    if len(names) >= 2:
        A0, B0 = names[0], names[1]
        d = (per_sit[B0]["cos"]["exact_clear_chosen"] < 0).astype(float) - (per_sit[A0]["cos"]["exact_clear_chosen"] < 0).astype(float)
        summ["paired"] = dict(diff=f"{B0} - {A0} exact collision (chosen)", mean=round(float(d.mean()), 4), ci95=boot(d, groups))
        if "bench" in per_sit[A0]:
            gb = sets["bench"]["meta"][:, 0]
            d2 = per_sit[B0]["bench"]["grid_free_chosen"].astype(float) - per_sit[A0]["bench"]["grid_free_chosen"].astype(float)
            summ["paired_bench"] = dict(diff=f"{B0} - {A0} grid free (chosen)", mean=round(float(d2.mean()), 4), ci95=boot(d2, gb))
    # E1: every pair, every metric (B - A, situations resampled by scene); per family for the chosen collision
    metric = dict(exact_collision_chosen=lambda r: (r["exact_clear_chosen"] < 0).astype(float),
                  exact_collision_single=lambda r: (r["exact_clear_single"] < 0).astype(float),
                  exact_any_of_k_free=lambda r: r["exact_any_free"].astype(float),
                  exact_hand_collision_chosen=lambda r: (r["exact_hand_clear_chosen"] < 0).astype(float),
                  goal_err_m=lambda r: r["goal_err"].astype(float))
    if a.natural:
        metric.update(plan_skate=lambda r: r["plan_skate"].astype(float),
                      plan_selfpen=lambda r: r["plan_selfpen"].astype(float),
                      plan_arm_free_raise=lambda r: r["plan_arm_free_raise"].astype(float),
                      plan_jerk_arm=lambda r: r["plan_jerk_arm"].astype(float))
    pairs = {}
    for A0, B0 in itertools.combinations(names, 2):
        P = {}
        for mname, fn in metric.items():
            d = fn(per_sit[B0]["cos"]) - fn(per_sit[A0]["cos"])
            P[mname] = dict(mean=round(float(d.mean()), 4), ci95=[round(x, 4) for x in boot(d, groups)])
        dch = metric["exact_collision_chosen"](per_sit[B0]["cos"]) - metric["exact_collision_chosen"](per_sit[A0]["cos"])
        P["per_family_exact_collision_chosen"] = {
            FAMS[f]: dict(n=int((fam == f).sum()), mean=round(float(dch[fam == f].mean()), 4),
                          ci95=[round(x, 4) for x in boot(dch[fam == f], groups[fam == f])]) for f in range(len(FAMS)) if (fam == f).any()}
        if "bench" in per_sit[A0]:
            gb = sets["bench"]["meta"][:, 0]
            d2 = per_sit[B0]["bench"]["grid_free_chosen"].astype(float) - per_sit[A0]["bench"]["grid_free_chosen"].astype(float)
            P["bench_grid_free_chosen"] = dict(mean=round(float(d2.mean()), 4), ci95=[round(x, 4) for x in boot(d2, gb)])
        pairs[f"{B0} - {A0}"] = P
    summ["pairs"] = pairs
    summ["info"]["seconds"] = round(time.time() - t_start)
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    np.savez_compressed(out / "per_situation.npz", fam=fam, scene=cos["meta"][:, 0], world=cos["meta"][:, 2],
                        t0=cos["meta"][:, 3], sel=sel, start_clear=start_clear[sel],
                        **{f"{n}_{s}_{k}": v for n, R in per_sit.items() for s, r in R.items() for k, v in r.items()})
    print(json.dumps({n: {k: summ[n][k] for k in ("cos_all", "bench") if k in summ[n]} for n in names}))
    if "paired" in summ:
        print(json.dumps(summ["paired"]), json.dumps(summ.get("paired_bench")))


if __name__ == "__main__":
    main()
