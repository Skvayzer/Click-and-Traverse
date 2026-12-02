#!/usr/bin/env python3
"""Train the whole-body flow-matching planner on data from scripts/planner_collect.py.

Holds the training split in memory (grids as uint8), samples random batches, and trains with AdamW, a cosine
schedule and an EMA of the weights (the EMA is what is evaluated and saved). Held-out scenes are split by scene id
into a validation half (monitored here) and a test half (for scripts/planner_eval.py only). Every --eval-every
steps it logs the validation flow loss and a quick kinematic check of sampled chunks (collision-free share of 4
samples on 256 validation situations, with and without the scene).

    python scripts/planner_train.py --data DATA --out TRAIN --steps 60000 --device cuda:0
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]


def held_out_halves(meta, seed=0):
    """Split held-out examples by scene id into validation and test halves (boolean masks)."""
    scenes = np.unique(meta[:, 0])
    if len(scenes) < 2:                                   # smoke tests: one held-out scene serves both roles
        everything = np.ones(len(meta), bool)
        return everything, everything
    rng = np.random.default_rng(seed)
    val_scenes = set(rng.permutation(scenes)[: len(scenes) // 2].tolist())
    val = np.array([s in val_scenes for s in meta[:, 0]])
    return val, ~val


def to_torch(arrays, device, idx=None):
    import torch
    sel = (lambda a: a) if idx is None else (lambda a: a[idx])
    return {k: torch.as_tensor(np.ascontiguousarray(sel(v)), device=device) for k, v in arrays.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--scene-dropout", type=float, default=0.15)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drop-stopped", type=float, metavar="SPEED",
                   help="drop windows slower than SPEED m/s in CAT courses, passages and table edges (planner v2)")
    p.add_argument("--init", type=Path, help="warm start from this planner.pt (weights and normalizer kept)")
    p.add_argument("--goal-mode", choices=("ref", "chord"), default="ref",
                   help="E1-LF: 'chord' replaces the goal of every example of source --goal-source (COS-built data) by the "
                        "chord goal of scripts/cos_planner_eval.chord_goals (train and held-out); other examples unchanged")
    p.add_argument("--goal-source", type=int, default=10)
    p.add_argument("--chord-bank", type=Path,
                   help="E1-LF2: bank manifest with a start and goal per scene; with --goal-mode chord the examples of other "
                        "sources (planner-v1 rollouts, meta[:, 0] = bank scene index) get the chord goal of their scene's "
                        "start->goal line")
    # natural motion (docs/cos_natural_motion.md, S3)
    p.add_argument("--hist", type=int, default=0, help="executed-history prefix frames (3 = t0-0.3/-0.2/-0.1 s); 0 = off")
    p.add_argument("--hist-dropout", type=float, default=0.3, help="share of examples trained with the history unknown")
    p.add_argument("--aux", default="", help="kinematic auxiliary losses, e.g. 'vel0=0.5,deriv=0.5,skate=0.05,self=0.05,"
                                             "clear=0.05' (cat_mjlab/planner/aux_losses.py); empty = off")
    p.add_argument("--aux-warmup", type=int, default=5000, help="aux loss weights ramp linearly from 0 over these steps")
    p.add_argument("--aux-batch", type=int, default=128, help="examples of each batch the auxiliary losses use")
    p.add_argument("--aux-margin", type=float, default=0.02)
    p.add_argument("--selfcol-calib", type=Path, help="self-collision calibration json (per-pair slack)")
    p.add_argument("--cos-share", type=float, default=0,
                   help="draw this share of every batch from COS examples (meta source == --goal-source), the rest from the "
                        "other sources; 0 = uniform over all examples (E1)")
    p.add_argument("--max-minutes", type=float, default=0,
                   help="stop cleanly after this many minutes (saving resume.pt) so a chained job continues; 0 = no limit")
    args = p.parse_args(argv)
    import torch
    import mujoco
    from cat_mjlab.model import assemble_training_xml
    from cat_mjlab.planner.data import drop_stopped, load_split
    from cat_mjlab.planner.metrics import ChunkScorer
    from cat_mjlab.planner.model import FlowPlanner, Normalizer, cond_state, flow_loss, sample
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    keep = None
    if args.drop_stopped is not None:
        keep = drop_stopped(json.loads((Path(args.data) / "info.json").read_text()), speed=args.drop_stopped)
    train = load_split(args.data, "train", keep=keep)
    held = load_split(args.data, "test", keep=keep)
    if args.goal_mode == "chord":
        sys.path.insert(0, str(ROOT / "scripts"))
        from cos_planner_eval import chord_goals
        if args.chord_bank:
            scenes = json.loads(args.chord_bank.read_text())["scenes"]
            b_start = np.array([sc["start"][:2] for sc in scenes], np.float64)
            b_goal = np.array([sc["goal"][:2] for sc in scenes], np.float64)
        for name, D in (("train", train), ("held", held)):
            m = D["meta"][:, 4].astype(int) == args.goal_source
            g = np.array(D["goal"], dtype=np.float32)
            if m.any():
                g[m] = chord_goals(g[m], D["pose"][m])
            nb = 0
            if args.chord_bank and (~m).any():
                r = ~m; sid = D["meta"][r, 0].astype(int)
                s0, g0 = b_start[sid], b_goal[sid]
                th = np.arctan2(g0[:, 1] - s0[:, 1], g0[:, 0] - s0[:, 0])
                pose = np.asarray(D["pose"][r], np.float64); c, sn = np.cos(th), np.sin(th)
                dx, dy = pose[:, 0] - s0[:, 0], pose[:, 1] - s0[:, 1]
                pc = np.stack((c * dx + sn * dy, -sn * dx + c * dy, pose[:, 2] - th), 1)      # pose in the scene's chord frame
                g[r] = chord_goals(g[r], pc); nb = int(r.sum())
            D["goal"] = g
            print(json.dumps(dict(goal_mode="chord", split=name, transformed=int(m.sum()), bank_chord=nb, of=int(len(m)))),
                  flush=True)
    val_mask, _ = held_out_halves(held["meta"], args.seed)
    val = {k: v[val_mask] for k, v in held.items()}
    print(json.dumps(dict(train=len(train["state"]), val=len(val["state"]), load_s=round(time.time() - t0, 1),
                          grid_gb=round(train["grid"].nbytes / 2**30, 2))), flush=True)
    device = torch.device(args.device)
    norm = Normalizer(train["state"], train["goal"], train["chunk"]).to(device)
    cpu = {k: torch.as_tensor(v) for k, v in train.items()}       # grids stay uint8 in host memory
    config = dict(width=args.width, layers=args.layers) | (dict(hist=args.hist) if args.hist else {})
    if args.hist and "hist" not in train:
        raise ValueError("--hist needs shards with hist/histok files (scripts/cos_planner_data.py --hist)")
    H_N = args.hist
    cst = lambda b: cond_state(norm, b["state"], b.get("hist"), b.get("hist_ok"), H_N)
    model = FlowPlanner(**config).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=True)
        if ck["config"] != config:
            raise ValueError(f"--init has config {ck['config']}")
        model.load_state_dict(ck["model"]); norm.load_state_dict(ck["norm"])
        print(json.dumps(dict(init=str(args.init), init_step=ck.get("step"))), flush=True)
    ema = copy.deepcopy(model).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99))
    sched = lambda step: min(1., (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1., step / args.steps)))
    mj_model = mujoco.MjModel.from_xml_string(assemble_training_xml())
    scorer = ChunkScorer(mj_model, device)
    aux = None
    if args.aux:
        from cat_mjlab.planner.aux_losses import AuxLosses
        weights = {k: float(v) for k, v in (kv.split("=") for kv in args.aux.split(","))}
        calib = str(args.selfcol_calib) if args.selfcol_calib else None
        aux = AuxLosses(mj_model, norm, device, weights=weights, margin=args.aux_margin, calib=calib)
        print(json.dumps(dict(aux=weights, aux_batch=args.aux_batch, selfcol_calib=str(args.selfcol_calib))), flush=True)
    rng = np.random.default_rng(args.seed)
    vsel = rng.choice(len(val["state"]), min(256, len(val["state"])), replace=False)
    vb = to_torch(val, device, vsel)
    gt_clear = scorer.score(vb["chunk"][:, None], vb["grid"], vb["goal"])["min_clear"][:, 0]
    print(json.dumps(dict(params_m=round(params / 1e6, 2), val_gt_collision_free=round(float((gt_clear >= -0.01).float().mean()), 3))), flush=True)

    def batch(idx):
        return {k: v[idx].to(device, non_blocking=True) for k, v in cpu.items()}

    def val_loss(m, n_batches=8):
        losses = []
        for i in range(n_batches):
            sel = np.arange(i * 256, min((i + 1) * 256, len(val["state"])))
            if not len(sel):
                break
            b = to_torch(val, device, sel)
            torch.manual_seed(1000 + i)
            losses.append(float(flow_loss(m, norm.norm("chunk", b["chunk"]), cst(b),
                                          norm.norm("goal", b["goal"]), b["grid"], scene_dropout=0.0)))
        return float(np.mean(losses))

    def quick_eval(m):
        out = {}
        for use_scene in (True, False):
            x = sample(m, cst(vb), norm.norm("goal", vb["goal"]), vb["grid"], use_scene=use_scene, samples=4)
            s = scorer.score(norm.denorm("chunk", x), vb["grid"], vb["goal"])
            key = "scene" if use_scene else "blind"
            out[f"{key}_collision_free"] = round(float((s["min_clear"] >= -0.01).float().mean()), 3)
            out[f"{key}_goal_err_m"] = round(float(s["goal_err"].mean()), 3)
        return out

    src = train["meta"][:, 4].astype(int) == args.goal_source
    cos_idx, oth_idx = np.nonzero(src)[0], np.nonzero(~src)[0]
    if args.cos_share > 0 and (not len(cos_idx) or not len(oth_idx)):
        raise ValueError("--cos-share needs both COS and other examples")
    print(json.dumps(dict(cos_examples=int(len(cos_idx)), other_examples=int(len(oth_idx)), cos_share=args.cos_share)), flush=True)

    def save_all(step):
        torch.save(dict(schema="wbp-planner-v1", model=ema.state_dict(), norm=norm.state_dict(), config=config, step=step,
                        args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}), args.out / "planner.pt")
        tmp = args.out / "resume.pt.tmp"
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), norm=norm.state_dict(),
                        step=step, rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), tmp)
        tmp.replace(args.out / "resume.pt")

    start = 0
    if (args.out / "resume.pt").exists():
        rk = torch.load(args.out / "resume.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(rk["model"]); ema.load_state_dict(rk["ema"]); opt.load_state_dict(rk["opt"])
        norm.load_state_dict(rk["norm"]); rng.bit_generator.state = rk["rng"]; torch.set_rng_state(rk["torch_rng"])
        if rk.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rk["cuda_rng"])
        start = rk["step"] + 1
        print(json.dumps(dict(resumed_from_step=rk["step"])), flush=True)
        if start > args.steps:
            print("TRAIN DONE " + json.dumps(dict(steps=args.steps, already=True)), flush=True)
            return

    model.train()
    t0, last = time.time(), time.time()
    running, running_aux = [], {}
    for step in range(start, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = args.lr * sched(step)
        if args.cos_share > 0:
            nc = int(round(args.cos_share * args.batch))
            idx = torch.as_tensor(np.concatenate((cos_idx[rng.integers(0, len(cos_idx), nc)],
                                                  oth_idx[rng.integers(0, len(oth_idx), args.batch - nc)])))
        else:
            idx = torch.as_tensor(rng.integers(0, len(train["state"]), args.batch))
        b = batch(idx)
        if H_N:
            b["hist_ok"] = b["hist_ok"] * (torch.rand(len(idx), device=device) >= args.hist_dropout).float()
        x1n = norm.norm("chunk", b["chunk"])
        if aux is None:
            loss = flow_loss(model, x1n, cst(b), norm.norm("goal", b["goal"]), b["grid"], scene_dropout=args.scene_dropout)
        else:
            loss, x1_hat, tt = flow_loss(model, x1n, cst(b), norm.norm("goal", b["goal"]), b["grid"],
                                         scene_dropout=args.scene_dropout, return_x1_hat=True)
            na = min(args.aux_batch, len(idx))
            la, parts = aux(x1_hat[:na], x1n[:na], tt[:na], b["state"][:na], b["grid"][:na])
            loss = loss + min(1.0, step / max(1, args.aux_warmup)) * la
            for k, v in parts.items():
                running_aux.setdefault(k, []).append(v)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
        running.append(float(loss))
        if step % args.log_every == 0:
            rate = args.log_every / max(1e-6, time.time() - last); last = time.time()
            print(json.dumps(dict(step=step, loss=round(float(np.mean(running)), 4), grad=round(float(grad), 3),
                                  lr=round(args.lr * sched(step), 6), steps_per_s=round(rate, 1),
                                  **{"aux_" + k: round(float(np.mean(v)), 4) for k, v in running_aux.items()})), flush=True)
            running, running_aux = [], {}
        if step % args.eval_every == 0 and step > 0 or step == args.steps:
            ema.eval()
            record = dict(step=step, val_loss=round(val_loss(ema), 4), **quick_eval(ema), minutes=round((time.time() - t0) / 60, 1))
            print("EVAL " + json.dumps(record), flush=True)
            save_all(step)
        if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes and step < args.steps:
            save_all(step)
            print("TRAIN PAUSED " + json.dumps(dict(step=step, minutes=round((time.time() - t0) / 60, 1))), flush=True)
            return
    print("TRAIN DONE " + json.dumps(dict(steps=args.steps, minutes=round((time.time() - t0) / 60, 1))), flush=True)


if __name__ == "__main__":
    main()
