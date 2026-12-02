"""E5 (rss2027_experiments/e5/LOG.md): closed loop COS planner -> BlinkMimic tracker in the COS test scenes, no oracle route.

B3's simulator (tools/cos_obstacle_eval.py): all scenes in one MuJoCo model, scene k shifted k * spacing along x, static boxes.
World k starts at the human reference's first frame (pose + velocity) and runs for --episode_s seconds. Its tracker reference
is a per-world buffer in a MotionLib that is rewritten online:
  --mode planner : every --dt s the whole-body planner (cat_mjlab/planner, Konstantin's FlowPlanner) plans a 2 s chunk from the
                   robot's measured state toward a look-ahead point on the start->goal chord (no human route), K samples,
                   online best-of rule; the chunk is upsampled to 50 Hz (Catmull-Rom) and written into the buffer.
                   --rtc 1: soft real-time chunking (PiGDM guidance toward the previous chunk's remaining frames, soft mask)
                   and a continuous reference; --rtc 0: hard switch (new chunk from the robot's pose).
  --mode oracle  : the buffer holds the human reference (own timing), then its last frame (B3 reproduction).
Records per world: qpos per step (chord frame), goal step (C4 goal test), first contact / hand contact, tracker failure,
physical fall; per replan: look-ahead point, chosen sample, sample clearances. Scoring: tools/e5_score.py.

  PYTHONPATH=src:$CAT python tools/e5_closed_loop.py CKPT --scenes test200.jsonl --out DIR --mode planner \
      --planner planner.pt --rtc 1 --dt 0.5 --speed 0.15 --train_xml g1_training.xml --cat_root $CAT
"""

import argparse
import json
import math
import os
import sys
import tempfile
import time
import types

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("ckpt")
parser.add_argument("--scenes", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--mode", choices=("planner", "oracle"), default="planner")
parser.add_argument("--planner", default="/l/users/konstantin.smirnov/cos/c2/planner_cos_v1/train/planner.pt")
parser.add_argument("--rtc", type=int, default=1)
parser.add_argument("--dt", type=float, default=0.5, help="replan interval (s)")
parser.add_argument("--speed", type=float, default=0.15, help="operator speed along the chord (m/s)")
parser.add_argument("--horizon", type=float, default=2.0, help="look-ahead time of the local goal (s) = planner horizon")
parser.add_argument("--samples", type=int, default=4)
parser.add_argument("--ode_steps", type=int, default=6)
parser.add_argument("--cfg", type=float, default=2.0, help="classifier-free guidance weight")
parser.add_argument("--beta", type=float, default=5.0, help="RTC max guidance weight")
parser.add_argument("--rtc_window", type=int, default=0,
                    help="RTC pinned window in planner frames (0 = the whole overlap (2 s - dt) / 0.1; capped at the overlap)")
parser.add_argument("--clear_cap", type=float, default=0.10)
parser.add_argument("--side_penalty", type=float, default=0.02)
parser.add_argument("--switch_penalty", type=float, default=0.0,
                    help="online rule's penalty per m of disagreement with the replaced chunk over the next 1 s (C4: 0.1)")
parser.add_argument("--no_offsets", action="store_true", help="all samples aim at the chord heading (no +-90 deg)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--episode_s", type=float, default=20.0)
parser.add_argument("--spacing", type=float, default=30.0)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--offset", type=int, default=0, help="first scene row (with --limit: a part of the set; merge with e5_merge.py)")
parser.add_argument("--score_batch", type=int, default=60000, help="ChunkScorer frames per batch (lower = less GPU memory)")
parser.add_argument("--train_xml", default="/l/users/artem.voronov/rss_exp/e5/g1_training.xml")
parser.add_argument("--cat_root", default=os.path.expanduser("~/Click-and-Traverse-Mjlab"))
parser.add_argument("--no_obstacles", action="store_true")
parser.add_argument("--robot_mass", choices=("bm", "34kg", "training_raw"), default="bm",
                    help="34kg: BlinkMimic's MJCF (its collision geometry) with the inertials of our 34.4 kg training model (W7)")
parser.add_argument("--guide", choices=("chord", "geodesic"), default="chord",
                    help="local-goal path: the start->goal chord, or a 2D geodesic around walking-blocking boxes (no human route)")
parser.add_argument("--geo_inflate", type=float, default=0.12, help="geodesic guide: blocked within this distance of a box footprint (m)")
parser.add_argument("--save_plans", action="store_true",
                    help="also write plans.npz (for videos): per replan all K sampled chunks as world-frame qpos keyframes, the "
                         "chosen index, sample clearances and scores, the look-ahead point; per scene the guide polyline; per step "
                         "the touched box. Off: outputs and RNG use are unchanged")
args = parser.parse_args()

# cat_mjlab modules (planner, grid, exact geometry) without cat_ppo: cat_mjlab.model is replaced by a stub that serves the
# exported training MJCF (our 34.4 kg G1 = the planner's and the scorer's model).
sys.path.insert(0, args.cat_root)
_xml = open(args.train_xml).read()
_stub = types.ModuleType("cat_mjlab.model")
_stub.assemble_training_xml = lambda *a, **k: _xml
sys.modules["cat_mjlab.model"] = _stub

import mujoco
import torch

torch.manual_seed(args.seed)

import blinkmimic.g1.g1_constants as g1c
import blinkmimic.networks as networks
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import CONTROL_DT, MotionLib, _gradient
from blinkmimic.networks import Policy, policy_kwargs
from blinkmimic.robot import get_robot
from blinkmimic.rotations import quat_to_mat, so3_log

from cat_mjlab.exact_geometry import ExactGeometry
from cat_mjlab.planner.data import FRAME_DIM, GOAL_DIM, H, STATE_DIM, euler_zyx, quat_from_euler
from cat_mjlab.planner.grid import NX, NY, NZ, cell_centres, heading_of, quantize, to_world, wrap
from cat_mjlab.planner.metrics import ChunkScorer
from cat_mjlab.planner.model import FlowPlanner, Normalizer
from cat_mjlab.planner.online import heading_offsets, planner_state

dev = "cuda:0"
T_EP = int(round(args.episode_s / CONTROL_DT))
L = T_EP + 60                                     # frames per world buffer (never reaches the clip end within the episode)
REPLAN = int(round(args.dt / CONTROL_DT))
CHUNK_DT = 0.1
UP = int(round(CHUNK_DT / CONTROL_DT))            # 5 sim frames per planner frame
NCH = H * UP                                      # 100 sim frames per chunk

rows = [json.loads(l) for l in open(args.scenes) if l.strip()]
rows = rows[args.offset:]
if args.limit:
    rows = rows[: args.limit]
scenes = []
for r in rows:
    s = next(json.loads(l) for l in open(os.path.join(r["folder"], "scenes.jsonl")) if json.loads(l)["scene"] == r["scene"])
    q = np.load(os.path.join(r["folder"], "motions", f"{s['window']}.npz"))["M"].astype(np.float64)
    scenes.append(dict(scene=r["scene"], family=r["family"], boxes=s["boxes"], qpos=q))
C = len(scenes)
shift = np.array([[k * args.spacing, 0.0] for k in range(C)])

# ------------------------------------------------------------------ reference buffers (one clip of L frames per world)
tmp = tempfile.mkdtemp(prefix="e5_", dir=os.environ.get("TMPDIR"))
for k, s in enumerate(scenes):
    M = s["qpos"].copy()
    if args.mode == "oracle":
        buf = np.concatenate([M, np.repeat(M[-1:], max(0, L - len(M)), 0)])[:L]
    else:                                           # frames 0, 1 = the human's (start velocity as B3), then held
        buf = np.concatenate([M[:2], np.repeat(M[1:2], L - 2, 0)])
    buf[:, 0] += k * args.spacing
    np.savez(os.path.join(tmp, f"s{k:03d}.npz"), qpos=buf.astype(np.float32), fps=np.float32(50.0))

_base_spec = g1c.get_spec


def transplant_inertials(spec):
    """W7: shared bodies get the 34.4 kg model's inertials (compiled values, principal frame); bodies only in the 34.4 kg model
    (fixed Dex3 finger links) are added under the same parent with their inertials and no geoms; BlinkMimic-only fixed bodies
    (head, sensors, rubber hands, ...) become massless (their mass is inside the 34.4 kg model's torso / pelvis / wrists)."""
    tm = mujoco.MjModel.from_xml_string(_xml)
    tname = {tm.body(i).name: i for i in range(tm.nbody)}
    sb = {b.name: b for b in spec.bodies}
    for name, b in sb.items():
        if name in ("world", ""):
            continue
        b.explicitinertial = True
        if name in tname:
            i = tname[name]
            b.mass = float(tm.body_mass[i]); b.ipos = tm.body_ipos[i].tolist(); b.iquat = tm.body_iquat[i].tolist()
            b.inertia = tm.body_inertia[i].tolist()
        else:
            b.mass = 1e-6; b.inertia = [1e-9, 1e-9, 1e-9]
    for name, i in tname.items():
        if name in sb or name in ("world", "debug_axis") or tm.body_jntnum[i] > 0:
            continue
        parent = tm.body(int(tm.body_parentid[i])).name
        if parent not in sb:
            continue
        nb = sb[parent].add_body(name=name, pos=tm.body_pos[i].tolist(), quat=tm.body_quat[i].tolist())
        nb.explicitinertial = True
        nb.mass = float(tm.body_mass[i]); nb.ipos = tm.body_ipos[i].tolist(); nb.iquat = tm.body_iquat[i].tolist()
        nb.inertia = tm.body_inertia[i].tolist()
        sb[name] = nb
    return spec


def training_raw_spec():
    """W7(a): Konstantin's 34.4 kg MJCF as is, stripped of its scene parts (floor, light, actuators, sensors, debug body)."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(_xml)
    for tag in ("actuator", "sensor", "contact", "keyframe"):
        for el in root.findall(tag):
            root.remove(el)
    wb = root.find("worldbody")
    for el in list(wb):
        if el.tag == "light" or (el.tag == "geom" and el.get("name") == "floor") or (el.tag == "body" and el.get("name") == "debug_axis"):
            wb.remove(el)
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = 0, 1
    return spec


def spec_with_boxes():
    spec = training_raw_spec() if args.robot_mass == "training_raw" else _base_spec()
    if args.robot_mass == "34kg":
        spec = transplant_inertials(spec)
    if args.no_obstacles:
        return spec
    for k, s in enumerate(scenes):
        for i, b in enumerate(s["boxes"]):
            c, h, y = b["center"], b["half"], float(b.get("yaw", 0.0))
            g = spec.worldbody.add_geom()
            g.name = f"cosbox_{k}_{i}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = [float(h[0]), float(h[1]), float(h[2])]
            g.pos = [float(c[0]) + k * args.spacing, float(c[1]), float(c[2])]
            g.quat = [np.cos(y / 2), 0.0, 0.0, np.sin(y / 2)]
            g.contype, g.conaffinity = (2, 0) if os.environ.get("BM_UNIFIED", "0") == "1" else (1, 1)   # W8: proxy-only contact
            g.rgba = [0.55, 0.65, 0.8, 0.5]
    return spec


g1c.get_spec = spec_with_boxes
os.environ["BM_MOTION_GLOB"] = "*.npz"
robot = get_robot("g1")
import dataclasses

robot = dataclasses.replace(robot, motion_glob="*.npz", nconmax=256)
kin = Kinematics(robot, dev)
motion = MotionLib.from_dir(tmp, robot, kin, dev)
assert motion.names == [f"s{k:03d}" for k in range(C)]
assert bool((motion.clip_len == L).all()), "buffers must not be resampled"
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing)
ck = torch.load(args.ckpt, map_location=dev)
a_ = ck["args"]
widths = lambda key: tuple(int(x) for x in a_.get(key, "2048,1024,512,256").split(","))  # noqa: E731
pi = Policy(mdp.obs_dim, motion.goal_dim(a_["goal_frames"]), robot.num_joints, hist=a_["hist"],
            enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"), **policy_kwargs(a_, robot)).to(dev)
pi.load_state_dict(ck["pi"]); pi.eval()
networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None

env = TrackingSim(make_sim(robot), C, robot, motion, mdp, dev, eval_mode=True, randomize=False)
mj = env.sim.mj_model
box_ids = [g for g in range(mj.ngeom) if "cosbox_" in (mj.geom(g).name or "")]
is_box = torch.zeros(mj.ngeom + 1, dtype=torch.bool, device=dev); is_box[box_ids] = True
hand_bodies = {b for b in range(mj.nbody) if any(t in (mj.body(b).name or "") for t in ("wrist", "hand"))}
is_hand = torch.zeros(mj.ngeom + 1, dtype=torch.bool, device=dev)
for g in range(mj.ngeom):
    if int(mj.geom_bodyid[g]) in hand_bodies:
        is_hand[g] = True
print(f"{C} scenes, {len(box_ids)} boxes, mode {args.mode}, rtc {args.rtc}, dt {args.dt}, speed {args.speed}, "
      f"robot mass {sum(float(mj.body_mass[i]) for i in range(mj.nbody) if (mj.body(i).name or '').startswith('robot/')):.2f} kg", flush=True)

# reference buffer [C, L, 36] (world qpos, incl. the scene shift), the source of truth for the MotionLib arrays
_q0 = np.stack([np.load(os.path.join(tmp, f"s{k:03d}.npz"))["qpos"] for k in range(C)])
ref = torch.as_tensor(_q0, dtype=torch.float32, device=dev)          # exact stored frames (quaternions as given)
shift_t = torch.as_tensor(shift, dtype=torch.float32, device=dev)
J = robot.num_joints


def refresh_motion():
    """Recompute every MotionLib array from ref (as MotionLib.__init__ does, per clip)."""
    p, quat, j = ref[..., :3], ref[..., 3:7], ref[..., 7:]
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    R = quat_to_mat(quat)                                                       # [C, L, 3, 3]
    v = torch.stack([_gradient(p[k], CONTROL_DT) for k in range(C)])
    qd = torch.stack([_gradient(j[k], CONTROL_DT) for k in range(C)])
    w = torch.zeros_like(p)
    w[:, 1:-1] = so3_log(R[:, 2:] @ R[:, :-2].transpose(-1, -2)) / (2 * CONTROL_DT)
    w[:, 0] = so3_log(R[:, 1] @ R[:, 0].transpose(-1, -2)) / CONTROL_DT
    w[:, -1] = so3_log(R[:, -1] @ R[:, -2].transpose(-1, -2)) / CONTROL_DT
    fl = lambda x: x.reshape(C * L, *x.shape[2:])  # noqa: E731
    m = motion
    m.root_p.copy_(fl(p)); m.root_R.copy_(fl(R)); m.root_v.copy_(fl(v)); m.root_w.copy_(fl(w))
    m.q.copy_(fl(j)); m.qd.copy_(fl(qd))
    for s0 in range(0, m.num_frames, 65536):
        e = min(s0 + 65536, m.num_frames)
        out = kin.forward(m.root_p[s0:e], m.root_R[s0:e], m.root_v[s0:e], m.root_w[s0:e], m.q[s0:e], m.qd[s0:e])
        m.body_p[s0:e], m.body_R[s0:e], m.body_v[s0:e], m.body_w[s0:e] = out[0], out[1], out[2], out[3]
    Rt = m.root_R.transpose(-1, -2)
    m.root_v_local.copy_((Rt @ m.root_v.unsqueeze(-1)).squeeze(-1))
    m.root_w_local.copy_((Rt @ m.root_w.unsqueeze(-1)).squeeze(-1))
    m.root_gz.copy_(m.root_R[:, 2, 2])


refresh_motion()

# ------------------------------------------------------------------ planner
G = ExactGeometry(dev, model=mujoco.MjModel.from_xml_string(_xml))
goal_xy = torch.as_tensor(np.stack([s["qpos"][-1, :2] for s in scenes]), dtype=torch.float32, device=dev)   # chord frame
start_xy = torch.as_tensor(np.stack([s["qpos"][0, :2] for s in scenes]), dtype=torch.float32, device=dev)
chord = goal_xy - start_xy
chord_len = chord.norm(dim=-1).clamp_min(1e-6)
chord_dir = chord / chord_len[:, None]
chord_yaw = torch.atan2(chord_dir[:, 1], chord_dir[:, 0])


def build_geodesic(cell=0.05, band=(0.35, 1.0), inflate=0.12, margin=1.5):
    """Per scene: a 2D grid (chord frame) whose cells are 'blocked' when within `inflate` of the footprint of a box that overlaps
    the leg/torso height band (overhead boxes for ducking and low boxes for stepping over do not block); geodesic distance to
    the goal (8-connected Dijkstra, entering a blocked cell costs 10x); per cell the steepest-descent successor. Returns
    flat arrays over all scenes and per-scene grid descriptors."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    succ_all, xy_all, desc, off = [], [], [], 0
    for k, sc in enumerate(scenes):
        gx, gy = sc["qpos"][-1, :2]; sx, sy = sc["qpos"][0, :2]
        x0, x1 = min(sx, gx) - margin, max(sx, gx) + margin; y0, y1 = min(sy, gy) - margin, max(sy, gy) + margin
        nx, ny = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
        X, Y = np.meshgrid(x0 + cell * (np.arange(nx) + .5), y0 + cell * (np.arange(ny) + .5), indexing="ij")
        blocked = np.zeros((nx, ny), bool)
        for b in sc["boxes"]:
            c, h, yw = np.asarray(b["center"]), np.asarray(b["half"]), float(b.get("yaw", 0.0))
            if c[2] - h[2] >= band[1] or c[2] + h[2] <= band[0]:
                continue
            dx, dy = X - c[0], Y - c[1]
            lx, ly = np.cos(yw) * dx + np.sin(yw) * dy, -np.sin(yw) * dx + np.cos(yw) * dy
            d = np.hypot(np.maximum(np.abs(lx) - h[0], 0), np.maximum(np.abs(ly) - h[1], 0))
            blocked |= d < inflate
        idx = np.arange(nx * ny).reshape(nx, ny)
        rows, cols, w = [], [], []
        for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            a = idx[max(0, -ddx):nx - max(0, ddx), max(0, -ddy):ny - max(0, ddy)]
            bb = idx[max(0, ddx):nx + min(0, ddx), max(0, ddy):ny + min(0, ddy)]
            ln = cell * np.hypot(ddx, ddy)
            rows.append(a.ravel()); cols.append(bb.ravel())
            w.append(ln * (1 + 9 * blocked.ravel()[bb.ravel()]))
        A = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny, nx * ny)).tocsr()
        gi = int(np.clip((gx - x0) // cell, 0, nx - 1)) * ny + int(np.clip((gy - y0) // cell, 0, ny - 1))
        D = dijkstra(A.T, indices=gi)                          # distance from every cell TO the goal
        D[~np.isfinite(D)] = 1e9
        Dg = D.reshape(nx, ny); best = idx.copy(); bestd = Dg.copy()
        for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            sh = np.full_like(Dg, 1e18); shi = idx.copy()
            sh[max(0, -ddx):nx + min(0, -ddx), max(0, -ddy):ny + min(0, -ddy)] = Dg[max(0, ddx):nx + min(0, ddx), max(0, ddy):ny + min(0, ddy)]
            shi[max(0, -ddx):nx + min(0, -ddx), max(0, -ddy):ny + min(0, -ddy)] = idx[max(0, ddx):nx + min(0, ddx), max(0, ddy):ny + min(0, ddy)]
            better = sh < bestd
            best = np.where(better, shi, best); bestd = np.where(better, sh, bestd)
        succ_all.append(best.ravel() + off); xy_all.append(np.stack((X.ravel(), Y.ravel()), 1))
        desc.append((x0, y0, nx, ny, off, gi + off)); off += nx * ny
    return (torch.as_tensor(np.concatenate(succ_all), device=dev), torch.as_tensor(np.concatenate(xy_all), dtype=torch.float32, device=dev),
            torch.as_tensor(np.array(desc, dtype=np.float64), device=dev))


if args.guide == "geodesic":
    geo_succ, geo_xy, geo_desc = build_geodesic(inflate=args.geo_inflate)


def geodesic_goal(origin, dist):
    """Look-ahead point [C, 2] `dist` [C] m along the steepest-descent path from origin [C, 2], and the path heading there."""
    x0, y0, nx, ny, off = geo_desc[:, 0], geo_desc[:, 1], geo_desc[:, 2].long(), geo_desc[:, 3].long(), geo_desc[:, 4].long()
    ix = ((origin[:, 0].double() - x0) / 0.05).floor().long().clamp(min=0); ix = torch.minimum(ix, nx - 1)
    iy = ((origin[:, 1].double() - y0) / 0.05).floor().long().clamp(min=0); iy = torch.minimum(iy, ny - 1)
    cur = off + ix * ny + iy
    pos = origin.clone(); run = torch.zeros(C, device=dev)
    for _ in range(400):
        nxt = geo_succ[cur]
        step = (geo_xy[nxt] - pos).norm(dim=-1)
        go = (run < dist) & (nxt != cur)
        if not bool(go.any()):
            break
        run = torch.where(go, run + step, run); pos = torch.where(go[:, None], geo_xy[nxt], pos); cur = torch.where(go, nxt, cur)
    ahead = geo_xy[geo_succ[geo_succ[cur]]] - pos
    hd = torch.where(ahead.norm(dim=-1) > 1e-6, torch.atan2(ahead[:, 1], ahead[:, 0]), chord_yaw)
    return pos, hd

def guide_polylines():
    """--save_plans: per scene the guide path from the start (steepest descent over the geodesic grid, or the chord)."""
    out = []
    if args.guide != "geodesic":
        return [np.stack((start_xy[k].cpu().numpy(), goal_xy[k].cpu().numpy())) for k in range(C)]
    succ, xy, desc = geo_succ.cpu().numpy(), geo_xy.cpu().numpy(), geo_desc.cpu().numpy()
    for k in range(C):
        x0, y0, nx, ny, off = desc[k, 0], desc[k, 1], int(desc[k, 2]), int(desc[k, 3]), int(desc[k, 4])
        sx, sy = scenes[k]["qpos"][0, :2]
        cur = off + min(max(int((sx - x0) // 0.05), 0), nx - 1) * ny + min(max(int((sy - y0) // 0.05), 0), ny - 1)
        pts = [(sx, sy)]
        for _ in range(4000):
            pts.append(tuple(xy[cur])); nxt = int(succ[cur])
            if nxt == cur:
                break
            cur = nxt
        pts.append(tuple(scenes[k]["qpos"][-1, :2]))
        out.append(np.asarray(pts, np.float32))
    return out


if args.mode == "planner":
    pk = torch.load(args.planner, map_location="cpu", weights_only=True)
    planner = FlowPlanner(**pk["config"]).to(dev).eval()
    planner.load_state_dict(pk["model"])
    for prm in planner.parameters():
        prm.requires_grad_(False)
    norm = Normalizer(np.zeros((2, STATE_DIM)), np.zeros((2, GOAL_DIM)), np.zeros((2, H, FRAME_DIM))).to(dev)
    norm.load_state_dict(pk["norm"])
    scorer = ChunkScorer(G.model, dev)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    K = args.samples
    offsets = torch.zeros(K, device=dev) if args.no_offsets else torch.tensor(heading_offsets(K), device=dev)
    # boxes, padded [C, B, ...] in the chord frame
    nb = max(len(s["boxes"]) for s in scenes)
    bc = torch.zeros(C, nb, 3, device=dev); bh = torch.full((C, nb, 3), -1.0, device=dev); by = torch.zeros(C, nb, device=dev)
    for k, s in enumerate(scenes):
        for i, b in enumerate(s["boxes"]):
            bc[k, i] = torch.tensor(b["center"]); bh[k, i] = torch.tensor(b["half"]); by[k, i] = float(b.get("yaw", 0.0))
    bvalid = bh[..., 0] > 0
    if args.no_obstacles:
        bvalid[:] = False
    local_cells = cell_centres(dev).reshape(1, -1, 3)

    # RTC soft mask over planner frames (index i = 0 .. H-1 = times 0.1 .. 2.0 s): overlap n frames
    n_ov = int(round((args.horizon - args.dt) / CHUNK_DT))
    if args.rtc_window > 0:
        if args.rtc_window > n_ov:
            print(f"rtc_window {args.rtc_window} > overlap {n_ov}: capped", flush=True)
        n_ov = min(args.rtc_window, n_ov)
    wmask = torch.zeros(H, device=dev)
    for i in range(min(n_ov, H)):
        if i == 0:
            wmask[i] = 1.0
        else:
            c = (n_ov - i) / n_ov
            wmask[i] = c * (math.exp(c) - 1) / (math.e - 1)
    print("rtc mask", [round(float(x), 3) for x in wmask], flush=True)

    # Catmull-Rom basis: 50 Hz samples u = 1 .. NCH (times 0.02 .. 2.0 s) from 21 keyframes (0 .. 2.0 s)
    basis = torch.zeros(NCH, H + 1)
    for u in range(1, NCH + 1):
        x = u / UP
        i = min(int(math.floor(x)), H - 1)
        t = x - i
        h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
        # tangents (per keyframe unit): m_i = (P_{i+1} - P_{i-1}) / 2, one-sided at the ends
        def tang(idx):
            e = torch.zeros(H + 1)
            if idx == 0:
                e[1] += 1; e[0] -= 1
            elif idx == H:
                e[H] += 1; e[H - 1] -= 1
            else:
                e[idx + 1] += 0.5; e[idx - 1] -= 0.5
            return e
        row = torch.zeros(H + 1)
        row[i] += h00; row[i + 1] += h01
        row += h10 * tang(i) + h11 * tang(i + 1)
        basis[u - 1] = row
    basis = basis.to(dev)


def box_sdf(points, w):
    """Exact SDF [n, P] of chord-frame points [n, P, 3] to the boxes of worlds w [n] (floor excluded)."""
    c, h, y, ok = bc[w], bh[w], by[w], bvalid[w]
    d = torch.full(points.shape[:2], 10.0, device=dev)
    for i in range(nb):
        p = points - c[:, i, None]
        cy, sy = torch.cos(y[:, i])[:, None], torch.sin(y[:, i])[:, None]
        lx = cy * p[..., 0] + sy * p[..., 1]; ly = -sy * p[..., 0] + cy * p[..., 1]
        q = torch.stack((lx, ly, p[..., 2]), -1).abs() - h[:, i, None]
        di = q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0)
        d = torch.where(ok[:, i, None], torch.minimum(d, di), d)
    return d


def scene_grid(origin, yaw, chunk=40):
    out = []
    for a in range(0, C, chunk):
        w = torch.arange(a, min(a + chunk, C), device=dev)
        pts = to_world(local_cells.expand(len(w), -1, -1), origin[w], yaw[w])
        out.append(quantize(box_sdf(pts, w)).reshape(len(w), NX, NY, NZ))
    return torch.cat(out)


def velocity(x, t, st, gl, tokens, null):
    v = planner(x, t, st, gl, tokens)
    if null is not None:
        v0 = planner(x, t, st, gl, null)
        v = v0 + args.cfg * (v - v0)
    return v.float()


def sample(state, goal, grid, Y=None, Wm=None):
    """Denormalized chunks [C, K, H, 35]; Y [C*K, H, 35] (normalized target) + Wm [C*K, H] -> RTC guidance."""
    m, k = goal.shape[:2]
    st = norm.norm("state", state).repeat_interleave(k, 0)
    gl = norm.norm("goal", goal.reshape(m * k, GOAL_DIM))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = planner.scene_tokens(grid, torch.ones(m, dtype=torch.bool, device=dev)).repeat_interleave(k, 0)
        null = planner.scene_tokens(None, torch.zeros(m * k, dtype=torch.bool, device=dev)) if args.cfg != 1.0 else None
    x = torch.randn((m * k, H, FRAME_DIM), device=dev, generator=gen)
    n = args.ode_steps
    for i in range(n):
        t = i / n
        tt = torch.full((m * k,), t, device=dev)
        if Y is None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                v = velocity(x, tt, st, gl, tokens, null)
        else:
            xg = x.detach().requires_grad_(True)
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                v = velocity(xg, tt, st, gl, tokens, null)
                x1 = xg + (1 - t) * v
                err = ((Y - x1.float()) * Wm[..., None]).detach()
                g, = torch.autograd.grad(x1.float(), xg, grad_outputs=err)
            r2 = (1 - t) ** 2 / (t**2 + (1 - t) ** 2)
            wgt = args.beta if t == 0 else min(args.beta, (1 - t) / (t * r2))
            v = v.detach() + wgt * g.float()
        x = (x + v / n).detach()
    return norm.denorm("chunk", x.float()).reshape(m, k, H, FRAME_DIM)


def robot_qpos_qvel():
    """Chord-frame qpos [C, 36] and MuJoCo-convention qvel [C, 35] of the robots."""
    idx = env.robot.indexing
    rq = env.sim.data.qpos[:, idx.free_joint_q_adr].clone()
    rv = env.sim.data.qvel[:, idx.free_joint_v_adr].clone()
    rq[:, :3] -= env.scene.env_origins
    rq[:, :2] -= shift_t
    d = env.robot.data
    return torch.cat((rq, d.joint_pos), -1), torch.cat((rv, d.joint_vel), -1)


def to_feat(qpos):
    """qpos [..., 36] -> (xy [..., 2], z, yaw, roll, pitch, joints [..., 29])."""
    roll, pitch, yaw = euler_zyx(qpos[..., 3:7])
    return qpos[..., :2], qpos[..., 2], yaw, roll, pitch, qpos[..., 7:]


log_replans = []
log_plans = []                              # --save_plans only
stats_acc = dict(replans=0, all_collide=0, chosen_clear=[], plan_ms=[])


def replan(fcur, active):
    """Plan for every world from its measured state at frame index fcur [C] (global frame ids); write the buffer."""
    t0 = time.time()
    qpos, qvel = robot_qpos_qvel()
    qpos = torch.nan_to_num(qpos); qvel = torch.nan_to_num(qvel).clamp(-50, 50)
    origin, yaw0 = qpos[:, :2], heading_of(qpos[:, 3:7])
    c0, s0 = yaw0.cos(), yaw0.sin()
    loc = lambda d: torch.stack((c0 * d[..., 0] + s0 * d[..., 1], -s0 * d[..., 0] + c0 * d[..., 1]), -1)  # noqa: E731
    state = planner_state(qpos, qvel)
    grid = scene_grid(origin, yaw0)
    # local goal: chord point v * horizon ahead of the robot's progress
    s = ((origin - start_xy) * chord_dir).sum(-1).clamp(min=0.0)
    s = torch.minimum(s, chord_len)
    sg = torch.minimum(s + args.speed * args.horizon, chord_len)
    P = start_xy + chord_dir * sg[:, None]
    gyaw = chord_yaw
    if args.guide == "geodesic":
        P, gyaw = geodesic_goal(origin, torch.full((C,), args.speed * args.horizon, device=dev))
        near = (goal_xy - origin).norm(dim=-1) <= args.speed * args.horizon          # last stretch: the goal itself
        P = torch.where(near[:, None], goal_xy, P); gyaw = torch.where(near, chord_yaw, gyaw)
    end = loc(P - origin)
    hd = wrap(gyaw - yaw0)[:, None] + offsets[None]
    spd = end.norm(dim=-1) / args.horizon
    goal = torch.stack((end[:, None, 0].expand(C, K), end[:, None, 1].expand(C, K), hd.sin(), hd.cos(),
                        spd[:, None].expand(C, K)), -1)
    k_local = fcur - motion.clip_start                                                 # frame within each world's clip
    wid = torch.arange(C, device=dev)
    Y = Wm = old_feat = None
    if (args.rtc or args.switch_penalty > 0) and log_replans:                                                       # previous chunk exists
        fi = (k_local[:, None] + UP * torch.arange(1, H + 1, device=dev)[None]).clamp(max=L - 1)   # [C, H]
        old = ref[wid[:, None], fi].clone(); old[..., :2] -= shift_t[:, None]
        oxy, oz, oyaw, oroll, opitch, oj = to_feat(old)
        if args.rtc == 2:
            # re-anchored RTC: the old plan's continuation seen from its own current pose, moved rigidly (SE(2)) onto the
            # robot: in the new chunk frame = old frames expressed in the old reference's current heading frame
            cur_old = ref[wid, k_local].clone(); cur_old[:, :2] -= shift_t
            pxy, _, pyaw, _, _, _ = to_feat(cur_old)
            fo, fy, cc, ss = pxy, pyaw, pyaw.cos(), pyaw.sin()
        else:
            fo, fy, cc, ss = origin, yaw0, c0, s0
        lxy = torch.stack((cc[:, None] * (oxy[..., 0] - fo[:, None, 0]) + ss[:, None] * (oxy[..., 1] - fo[:, None, 1]),
                           -ss[:, None] * (oxy[..., 0] - fo[:, None, 0]) + cc[:, None] * (oxy[..., 1] - fo[:, None, 1])), -1)
        feat = torch.cat((lxy, oz[..., None], wrap(oyaw - fy[:, None])[..., None], oroll[..., None], opitch[..., None], oj), -1)
        old_feat = feat
        if args.rtc:
            Y = norm.norm("chunk", feat).repeat_interleave(K, 0)
            Wm = wmask[None].expand(C * K, H)
    chunks = sample(state, goal, grid, Y, Wm)
    sc = scorer.score(chunks, grid, goal[:, 0], batch_frames=args.score_batch)
    score = sc["min_clear"].clamp(max=args.clear_cap) - args.side_penalty * offsets.sin().abs()[None]
    if args.switch_penalty > 0 and old_feat is not None:
        # online.py: mean disagreement over the next 1 s (pelvis xy + 0.2 m per rad of heading) with the replaced chunk
        gap = (chunks[:, :, :10, :2] - old_feat[:, None, :10, :2]).norm(dim=-1).mean(-1) \
            + 0.2 * wrap(chunks[:, :, :10, 3] - old_feat[:, None, :10, 3]).abs().mean(-1)
        score = score - args.switch_penalty * gap
    best = score.argmax(-1)
    pick = chunks[wid, best]                                                           # [C, H, 35]
    # keyframes (21) in the chord frame as (x, y, z, yaw(unwrapped), roll, pitch, joints)
    xy = origin[:, None] + torch.stack((c0[:, None] * pick[..., 0] - s0[:, None] * pick[..., 1],
                                        s0[:, None] * pick[..., 0] + c0[:, None] * pick[..., 1]), -1)
    yaw = yaw0[:, None] + pick[..., 3]
    if args.rtc == 1:                       # continuous reference (from the old reference's current pose)
        cur = ref[wid, k_local].clone(); cur[:, :2] -= shift_t
    else:                                   # hard switch / re-anchored RTC: the new reference starts at the robot
        cur = qpos
    cxy, cz, cyaw, croll, cpitch, cj = to_feat(cur)
    kxy = torch.cat((cxy[:, None], xy), 1)
    kyaw = torch.cat((cyaw[:, None], yaw), 1)
    kyaw = kyaw[:, :1] + torch.cumsum(torch.cat((torch.zeros_like(kyaw[:, :1]), wrap(kyaw[:, 1:] - kyaw[:, :-1])), 1), 1)
    kz = torch.cat((cz[:, None], pick[..., 2]), 1)
    kr = torch.cat((croll[:, None], pick[..., 4]), 1); kp = torch.cat((cpitch[:, None], pick[..., 5]), 1)
    kj = torch.cat((cj[:, None], pick[..., 6:]), 1)
    key = torch.cat((kxy, kz[..., None], kyaw[..., None], kr[..., None], kp[..., None], kj), -1)   # [C, 21, 35]
    up = torch.einsum("uk,ckd->cud", basis, key)                                       # [C, 100, 35]
    quat = quat_from_euler(up[..., 4], up[..., 5], up[..., 3])
    newq = torch.cat((up[..., :2] + shift_t[:, None], up[..., 2:3], quat, up[..., 6:]), -1)   # [C, 100, 36] world
    curq = torch.cat((kxy[:, 0] + shift_t, kz[:, :1], quat_from_euler(kr[:, 0], kp[:, 0], kyaw[:, 0]), kj[:, 0]), -1)
    act = active.clone()
    for k in torch.nonzero(act).flatten().tolist():
        a = int(k_local[k])
        if args.rtc != 1:
            ref[k, a] = curq[k]
        n = min(NCH, L - 1 - a)
        if n <= 0:
            continue
        ref[k, a + 1:a + 1 + n] = newq[k, :n]
        if a + 1 + n < L:
            ref[k, a + 1 + n:] = newq[k, n - 1]
    refresh_motion()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()                 # shared GPUs: hand the planner's scratch memory back before Warp's next graph
    ms = (time.time() - t0) * 1000
    cl = sc["min_clear"][wid, best]
    stats_acc["replans"] += int(act.sum()); stats_acc["all_collide"] += int(((sc["min_clear"] < 0).all(-1) & act).sum())
    stats_acc["chosen_clear"] += cl[act].tolist(); stats_acc["plan_ms"].append(ms)
    log_replans.append(dict(step=int(k_local[0]), P=(P).cpu().numpy().astype(np.float32), s=s.cpu().numpy().astype(np.float32),
                            best=best.cpu().numpy().astype(np.int8), clear=sc["min_clear"].cpu().numpy().astype(np.float32),
                            active=act.cpu().numpy()))
    if args.save_plans:                     # all K samples as world-frame (chord-frame, unshifted) qpos keyframes 0.1 .. 2.0 s
        cx, sx = c0[:, None, None], s0[:, None, None]
        axy = origin[:, None, None] + torch.stack((cx * chunks[..., 0] - sx * chunks[..., 1],
                                                   sx * chunks[..., 0] + cx * chunks[..., 1]), -1)        # [C, K, H, 2]
        aq = quat_from_euler(chunks[..., 4], chunks[..., 5], yaw0[:, None, None] + chunks[..., 3])
        kq = torch.cat((axy, chunks[..., 2:3], aq, chunks[..., 6:]), -1)                                 # [C, K, H, 36]
        wk = torch.cat((curq[:, None], newq[:, UP - 1::UP]), 1).clone()       # written reference keyframes 0 .. 2.0 s
        wk[..., :2] -= shift_t[:, None]
        log_plans.append(dict(kq=kq.cpu().numpy().astype(np.float32), score=score.cpu().numpy().astype(np.float32),
                              gyaw=gyaw.cpu().numpy().astype(np.float32),
                              origin=torch.cat((origin, yaw0[:, None]), -1).cpu().numpy().astype(np.float32),
                              key=wk.cpu().numpy().astype(np.float32)))


# ------------------------------------------------------------------ rollout
import warp as wp

wpd = env.sim.wp_data
clip_of = torch.arange(C, device=dev)
env.reset(clip_of, motion.clip_start[clip_of].clone())
Kf, Hh = a_["goal_frames"], a_["hist"]
hist = None
first_contact = torch.full((C,), -1, dtype=torch.long, device=dev)
if args.save_plans:                         # per step: index (within its scene) of a box in contact with the robot, else -1
    box_local = torch.full((mj.ngeom + 1,), -1, dtype=torch.long, device=dev)
    for g in box_ids:
        box_local[g] = int(mj.geom(g).name.split("_")[-1])
    contact_box = np.full((T_EP, C), -1, np.int16)
first_hand = torch.full((C,), -1, dtype=torch.long, device=dev)
fail_step = torch.full((C,), -1, dtype=torch.long, device=dev)
fall_step = torch.full((C,), -1, dtype=torch.long, device=dev)
goal_step = torch.full((C,), -1, dtype=torch.long, device=dev)
rec = np.zeros((T_EP, C, 36), np.float32)
rec_ref = np.zeros((T_EP, C, 3), np.float32)
body_err = np.zeros((T_EP, C), np.float32)
alive_rec = np.zeros((T_EP, C), bool)
t_start = time.time()
with torch.no_grad():
    for step in range(T_EP):
        alive = ~env.done_eval & (goal_step < 0)
        if args.mode == "planner" and step % REPLAN == 0:
            replan(env.f.clone(), alive)
        o = env.observe()
        hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        g = motion.goal(env.f, Kf)
        a = pi(hist, g)
        env.step(a)
        newly_failed = env.failed_eval & (fail_step < 0)
        fail_step = torch.where(newly_failed, torch.full_like(fail_step, step), fail_step)
        S = env.state()
        Rm = S[1]
        w_ = torch.sqrt(torch.clamp(1 + Rm[:, 0, 0] + Rm[:, 1, 1] + Rm[:, 2, 2], min=1e-9)) / 2
        quat = torch.stack((w_, (Rm[:, 2, 1] - Rm[:, 1, 2]) / (4 * w_), (Rm[:, 0, 2] - Rm[:, 2, 0]) / (4 * w_),
                            (Rm[:, 1, 0] - Rm[:, 0, 1]) / (4 * w_)), -1)
        qw = torch.cat((S[0], quat, S[4]), -1)
        qc = qw.clone(); qc[:, :2] -= shift_t
        rec[step] = qc.cpu().numpy(); alive_rec[step] = alive.cpu().numpy()
        fref = env.f
        rp = motion.root_p[fref].clone(); rp[:, :2] -= shift_t
        rec_ref[step] = rp.cpu().numpy()
        bp = kin.forward(*S)[0]
        body_err[step] = (bp - motion.body_p[fref]).norm(dim=-1).pow(2).mean(-1).sqrt().cpu().numpy()
        fell = (S[0][:, 2] < 0.40) | (Rm[:, 2, 2] < 0.5)
        fall_step = torch.where(fell & (fall_step < 0) & alive, torch.full_like(fall_step, step), fall_step)
        n = int(wp.to_torch(wpd.nacon)[0])
        if n:
            geom = wp.to_torch(wpd.contact.geom)[:n].long(); wid = wp.to_torch(wpd.contact.worldid)[:n].long()
            dist = wp.to_torch(wpd.contact.dist)[:n]
            gb = is_box[geom.clamp(min=0)]
            hit = (gb[:, 0] ^ gb[:, 1]) & (dist < 0)
            other = torch.where(gb[:, 0], geom[:, 1], geom[:, 0]).clamp(min=0)
            hit_w = torch.zeros(C, dtype=torch.bool, device=dev).index_put_((wid[hit],), torch.ones_like(wid[hit], dtype=torch.bool))
            hand_hit = hit & is_hand[other]
            hand_w = torch.zeros(C, dtype=torch.bool, device=dev).index_put_((wid[hand_hit],), torch.ones_like(wid[hand_hit], dtype=torch.bool))
            first_contact = torch.where(hit_w & (first_contact < 0) & ~env.failed_eval, torch.full_like(first_contact, step), first_contact)
            if args.save_plans and bool(hit.any()):
                cb = torch.full((C,), -1, dtype=torch.long, device=dev)
                cb[wid[hit]] = box_local[torch.where(gb[:, 0], geom[:, 0], geom[:, 1])[hit].clamp(min=0)]
                contact_box[step] = cb.cpu().numpy()
            first_hand = torch.where(hand_w & (first_hand < 0) & ~env.failed_eval, torch.full_like(first_hand, step), first_hand)
        # C4 goal test (our model's FK): pelvis and both ankle-roll bodies within 0.30 m xy of G
        pel, _, feet = G.keypoints(qc)
        pts = torch.cat((pel[:, None, :2], feet[:, :, :2]), 1)
        within = ((pts - goal_xy[:, None]).norm(dim=-1) <= 0.30).all(-1)
        goal_step = torch.where(within & (goal_step < 0) & ~env.done_eval, torch.full_like(goal_step, step), goal_step)
        env.f = torch.minimum(env.f, motion.clip_end[motion.clip_id[env.f]] - 1)
        if step % 250 == 0:
            print(f"step {step} alive {int(alive.sum())} goal {int((goal_step >= 0).sum())} failed {int(env.failed_eval.sum())} "
                  f"contact {int((first_contact >= 0).sum())} {time.time() - t_start:.0f}s", flush=True)
        if not bool(((~env.done_eval) & (goal_step < 0)).any()):
            rec, rec_ref, body_err, alive_rec = rec[: step + 1], rec_ref[: step + 1], body_err[: step + 1], alive_rec[: step + 1]
            if args.save_plans:
                contact_box = contact_box[: step + 1]
            break

os.makedirs(args.out, exist_ok=True)
gs, fc, fh, fs, fa = (x.cpu().numpy() for x in (goal_step, first_contact, first_hand, fail_step, fall_step))
res = []
for k, s in enumerate(scenes):
    end = gs[k] if gs[k] >= 0 else (fs[k] if fs[k] >= 0 else len(rec) - 1)
    before = lambda x: bool(x >= 0 and (gs[k] < 0 or x <= gs[k]))  # noqa: E731
    pe = np.linalg.norm(rec[: end + 1, k, :2] - rec_ref[: end + 1, k, :2], axis=-1)
    res.append(dict(scene=s["scene"], family=s["family"], goal_step=int(gs[k]), first_contact_step=int(fc[k]),
                    first_hand_contact_step=int(fh[k]), fail_step=int(fs[k]), fall_step=int(fa[k]),
                    goal_c4=bool(gs[k] >= 0), contact=before(fc[k]), hand_contact=before(fh[k]), failed=before(fs[k]),
                    fall=before(fa[k]), contact_any=bool(fc[k] >= 0),
                    clean_c4=bool(gs[k] >= 0 and not before(fc[k]) and not before(fs[k])),
                    time_to_goal_s=float(gs[k] * CONTROL_DT) if gs[k] >= 0 else None,
                    pelvis_ref_err_med_m=float(np.median(pe)), body_err_med_m=float(np.median(body_err[: end + 1, k])),
                    chord_m=float(chord_len[k]), steps=int(end + 1)))
json.dump(res, open(os.path.join(args.out, "per_scene.json"), "w"), indent=1)
np.savez_compressed(os.path.join(args.out, "rollouts.npz"), qpos=rec, alive=alive_rec, ref_root=rec_ref, body_err=body_err,
                    scenes=np.array([s["scene"] for s in scenes]))
if log_replans:
    np.savez_compressed(os.path.join(args.out, "replans.npz"), step=np.array([r["step"] for r in log_replans]),
                        P=np.stack([r["P"] for r in log_replans]), s=np.stack([r["s"] for r in log_replans]),
                        best=np.stack([r["best"] for r in log_replans]), clear=np.stack([r["clear"] for r in log_replans]),
                        active=np.stack([r["active"] for r in log_replans]))
if args.save_plans:
    poly = guide_polylines()
    pl = dict(goal_xy=goal_xy.cpu().numpy(), start_xy=start_xy.cpu().numpy(), contact_box=contact_box,
              guide_xy=np.concatenate(poly), guide_off=np.cumsum([0] + [len(x) for x in poly]),
              scenes=np.array([s["scene"] for s in scenes]), spacing=np.float32(args.spacing), control_dt=np.float32(CONTROL_DT))
    if log_replans:
        pl.update(step=np.array([r["step"] for r in log_replans]), P=np.stack([r["P"] for r in log_replans]),
                  best=np.stack([r["best"] for r in log_replans]), clear=np.stack([r["clear"] for r in log_replans]),
                  active=np.stack([r["active"] for r in log_replans]),
                  **{k: np.stack([r[k] for r in log_plans]) for k in ("kq", "score", "gyaw", "origin", "key")})
    np.savez_compressed(os.path.join(args.out, "plans.npz"), **pl)
summ = {k: round(float(np.mean([r[k] for r in res])), 4) for k in ("clean_c4", "goal_c4", "contact", "hand_contact", "failed", "fall")}
summ.update(n=C, wall_s=round(time.time() - t_start, 1),
            args={k: v for k, v in vars(args).items() if k != "save_plans" or v})   # flag off: summary unchanged
if stats_acc["replans"]:
    cc = np.array(stats_acc["chosen_clear"])
    summ["planner"] = dict(replans=stats_acc["replans"], all_samples_collide=round(stats_acc["all_collide"] / stats_acc["replans"], 4),
                           chosen_clear_p5_p50=[round(float(np.percentile(cc, 5)), 4), round(float(np.median(cc)), 4)],
                           chosen_collide=round(float((cc < 0).mean()), 4), plan_ms_median=round(float(np.median(stats_acc["plan_ms"])), 1))
json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k != "args"}), flush=True)
