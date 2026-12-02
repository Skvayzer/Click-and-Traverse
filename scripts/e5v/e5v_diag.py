#!/usr/bin/env python3
"""Planner vs tracker diagnostic: per scene three synchronized tiles - (1) the human reference M played kinematically,
(2) the oracle run (tracker following M; M as a blue ghost), (3) the planner loop (robot + the 50 Hz reference it was
given as a green ghost) - 2 scenes per 1920x1080 page, pages concatenated into one MP4. Also motion metrics per tile type
(foot skating, joint jerk) and the reference jumps at replan steps.

The planner run's 50 Hz reference is rebuilt from plans.npz['key'] (the 21 written keyframes per replan) with the loop's
Catmull-Rom basis; the rebuild is checked against rollouts.npz['ref_root'] (the reference root the tracker saw).

  MUJOCO_GL=egl python tools/e5v_diag.py --planner-run OUT/P --oracle-run OUT/O --scenes test200.jsonl --xml XML \
      --out DIR [--per-family 2] [--pick ids...] [--workers 4]
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e5v_render import ROLE_RGBA, add_line, add_ghost, build_model, outcome, OUT_RGB  # noqa: E402

DT = 0.02; H = 20; UP = 5; NCH = 100; FPS = 30
PW, PH, TOP, TW, TH = 1920, 1080, 40, 640, 520
ARM = slice(7 + 15, 7 + 29)


# ------------------------------------------------------------------ quaternion / euler (ZYX, as cat_mjlab.planner.data)
def euler(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def quat(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2), np.cos(yaw / 2), np.sin(yaw / 2)
    return np.stack((cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy), -1)


def cr_basis():
    B = np.zeros((NCH, H + 1))
    for u in range(1, NCH + 1):
        x = u / UP; i = min(int(math.floor(x)), H - 1); t = x - i
        h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2

        def tang(idx):
            e = np.zeros(H + 1)
            if idx == 0:
                e[1] += 1; e[0] -= 1
            elif idx == H:
                e[H] += 1; e[H - 1] -= 1
            else:
                e[idx + 1] += .5; e[idx - 1] -= .5
            return e
        row = np.zeros(H + 1); row[i] += h00; row[i + 1] += h01; row += h10 * tang(i) + h11 * tang(i + 1)
        B[u - 1] = row
    return B


BASIS = cr_basis()


def rebuild_reference(PL, k, M, T):
    """Planner-loop reference buffer (frames 0 .. T+60) of world k, chord frame, as e5_closed_loop.replan wrote it."""
    L = T + 160
    ref = np.repeat(M[1:2], L, 0).astype(np.float64); ref[0] = M[0]
    for r in range(len(PL["step"])):
        if not PL["active"][r, k]:
            continue
        a = int(PL["step"][r]); key = PL["key"][r, k].astype(np.float64)                 # [21, 36]
        ro, pi, ya = euler(key[:, 3:7])
        ya = ya[0] + np.concatenate([[0], np.cumsum(np.arctan2(np.sin(np.diff(ya)), np.cos(np.diff(ya))))])
        feat = np.concatenate([key[:, :3], ya[:, None], ro[:, None], pi[:, None], key[:, 7:]], 1)   # [21, 35]
        up = BASIS @ feat
        q = np.concatenate([up[:, :3], quat(up[:, 4], up[:, 5], up[:, 3]), up[:, 6:]], 1)
        n = min(NCH, L - 1 - a)
        ref[a + 1:a + 1 + n] = q[:n]; ref[a + 1 + n:] = q[n - 1]
    return ref


# ------------------------------------------------------------------ metrics
class Kin:
    def __init__(self, xml):
        import mujoco
        self.mj = mujoco
        self.m = build_model(xml, [], np.zeros(2)); self.d = mujoco.MjData(self.m)
        self.feet = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]

    def feet_pos(self, Q):
        out = np.zeros((len(Q), 2, 3))
        for i, q in enumerate(Q):
            self.d.qpos[:] = q; self.mj.mj_kinematics(self.m, self.d); out[i] = self.d.xpos[self.feet]
        return out


def motion_metrics(Q, feet, z0, thr=0.03):
    """Q [T, 36] at 50 Hz. Foot skating: horizontal foot speed (cm/s) on frames where the ankle is < thr above its floor
    height z0; joint jerk: mean |d3q/dt3| over joints (rad/s^3), all joints and arm joints."""
    v = np.linalg.norm(np.diff(feet[..., :2], axis=0), axis=-1) / DT                     # [T-1, 2]
    low = (feet[1:, :, 2] - z0[None]) < thr
    sk = v[low]
    j = np.diff(Q[:, 7:], n=3, axis=0) / DT**3
    return dict(skate_cm_s=100 * float(sk.mean()) if len(sk) else float("nan"),
                skate_p90_cm_s=100 * float(np.percentile(sk, 90)) if len(sk) else float("nan"),
                stance_frac=float(low.mean()), jerk=float(np.abs(j).mean()), jerk_arm=float(np.abs(j[:, 15:]).mean()))


def replan_jumps(ref, steps, active, T):
    """At each replan a (a > 0, a < T): reference step a -> a+1 vs the median step inside chunks; pelvis (cm), max joint (deg),
    and the velocity change across the boundary (pelvis m/s, joints rad/s max)."""
    d_pos = np.linalg.norm(np.diff(ref[:, :3], axis=0), axis=-1); d_j = np.abs(np.diff(ref[:, 7:], axis=0)).max(-1)
    bnd = [int(a) for a, ok in zip(steps, active) if ok and 0 < a < T - 2]
    inner = np.setdiff1d(np.arange(1, T - 2), np.array(bnd))
    dv_pos = [np.linalg.norm((ref[a + 1, :3] - ref[a, :3]) - (ref[a, :3] - ref[a - 1, :3])) / DT for a in bnd]
    dv_j = [np.abs((ref[a + 1, 7:] - ref[a, 7:]) - (ref[a, 7:] - ref[a - 1, 7:])).max() / DT for a in bnd]
    dvi_pos = np.linalg.norm(np.diff(ref[:T, :3], n=2, axis=0), axis=-1)[inner - 1] / DT
    dvi_j = np.abs(np.diff(ref[:T, 7:], n=2, axis=0)).max(-1)[inner - 1] / DT
    return dict(n=len(bnd), step_pos_cm=100 * float(np.mean(d_pos[bnd])) if bnd else float("nan"),
                step_pos_cm_inner=100 * float(np.median(d_pos[inner])),
                step_joint_deg=float(np.degrees(np.mean(d_j[bnd]))) if bnd else float("nan"),
                step_joint_deg_inner=float(np.degrees(np.median(d_j[inner]))),
                dvel_pos=float(np.mean(dv_pos)) if bnd else float("nan"), dvel_pos_inner=float(np.median(dvi_pos)),
                dvel_joint=float(np.mean(dv_j)) if bnd else float("nan"), dvel_joint_inner=float(np.median(dvi_j)))


# ------------------------------------------------------------------ rendering
def fonts():
    from PIL import ImageFont
    try:
        return (ImageFont.truetype("DejaVuSans-Bold.ttf", 19), ImageFont.truetype("DejaVuSans.ttf", 17),
                ImageFont.truetype("DejaVuSans-Bold.ttf", 24), ImageFont.truetype("DejaVuSans-Bold.ttf", 22))
    except OSError:
        from PIL import ImageFont as F
        f = F.load_default(); return f, f, f, f


def render_page(job):
    import mujoco
    from PIL import Image, ImageDraw
    a = job["args"]; scenes = job["scenes"]; out = job["out"]
    fb, fs, ft, fo = fonts()
    rows = []
    for sc in scenes:
        model = build_model(a["xml"], sc["boxes"], np.asarray(sc["goal"]))
        if model.vis.global_.offwidth < TW:
            model.vis.global_.offwidth = TW
        rr = mujoco.Renderer(model, width=TW, height=TH)
        datas = [mujoco.MjData(model) for _ in range(3)]; gd = mujoco.MjData(model)
        box_g = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"cos_box_{j}") for j in range(len(sc["boxes"]))]
        rows.append(dict(sc=sc, model=model, rr=rr, datas=datas, gd=gd, box_g=box_g, base=model.geom_rgba[box_g].copy(),
                         look=[None] * 3, flash=[-1] * 3, hit=[-1] * 3))
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[1] = opt.geomgroup[2] = 1; pert = mujoco.MjvPerturb()
    Tmax = max(max(len(s["human"]), s["oracle_T"], s["planner_T"]) for s in scenes)
    nf = int(math.ceil(Tmax * DT * FPS)) + FPS
    ff = shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    p = subprocess.Popen([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{PW}x{PH}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
                          "-profile:v", "high", "-g", str(2 * FPS), "-threads", "4", "-an", str(out)], stdin=subprocess.PIPE)
    titles = ["(1) human reference M, played kinematically", "(2) oracle: tracker follows M (blue ghost = M)",
              "(3) planner loop: robot + its 50 Hz reference (green ghost)"]
    for f in range(nf):
        s_glob = int(round(f * 50 / FPS))
        page = Image.new("RGB", (PW, PH), (20, 22, 28)); d = ImageDraw.Draw(page)
        d.text((12, 8), f"Planner vs tracker diagnostic  |  0.30 m/s  |  page {job['page']} of {job['npages']}  |  t = {s_glob * DT:4.1f} s",
               font=ft, fill=(255, 255, 255))
        for ri, R in enumerate(rows):
            sc = R["sc"]; model = R["model"]
            for ti in range(3):
                if ti == 0:
                    Q = sc["human"]; T = len(Q); ghost = None; cb = None
                elif ti == 1:
                    Q = sc["oracle_q"]; T = sc["oracle_T"]; cb = sc["oracle_cb"]
                    ghost = sc["human"][min(s_glob + sc["d_oracle"], len(sc["human"]) - 1)] if s_glob < T else None
                else:
                    Q = sc["planner_q"]; T = sc["planner_T"]; cb = sc["planner_cb"]
                    ghost = sc["planner_ref"][min(s_glob + sc["d_planner"], len(sc["planner_ref"]) - 1)] if s_glob < T else None
                t = min(s_glob, T - 1)
                dat = R["datas"][ti]; dat.qpos[:] = Q[t]; mujoco.mj_forward(model, dat)
                if R["box_g"]:
                    model.geom_rgba[R["box_g"]] = R["base"]
                    if cb is not None and t < len(cb) and cb[t] >= 0:
                        R["flash"][ti] = t + 15; R["hit"][ti] = int(cb[t])
                    if t <= R["flash"][ti] and 0 <= R["hit"][ti] < len(R["box_g"]):
                        model.geom_rgba[R["box_g"][R["hit"][ti]]] = (0.95, 0.1, 0.1, 0.75)
                cam = mujoco.MjvCamera(); cam.distance = sc["cam_dist"]; cam.elevation = -28.0; cam.azimuth = sc["cam_az"]
                tgt = Q[t, :2] + 0.4 * sc["cdir"]
                R["look"][ti] = tgt if R["look"][ti] is None else 0.92 * R["look"][ti] + 0.08 * tgt
                cam.lookat[:] = [R["look"][ti][0], R["look"][ti][1], 0.6]
                R["rr"].update_scene(dat, camera=cam, scene_option=opt)
                add_line(R["rr"].scene, mujoco, np.c_[Q[:t + 1:5, :2], np.full(len(Q[:t + 1:5]), 0.02)], (0.25, 0.25, 0.25, 0.8), 0.012)
                if ghost is not None:
                    add_ghost(R["rr"].scene, model, R["gd"], mujoco, opt, pert, ghost,
                              (0.3, 0.55, 1.0, 0.35) if ti == 1 else (0.2, 0.85, 0.35, 0.40))
                img = Image.fromarray(R["rr"].render())
                x, y = ti * TW, TOP + ri * TH
                page.paste(img, (x, y))
                d.rectangle((x, y, x + TW - 1, y + 26), fill=(0, 0, 0))
                d.text((x + 6, y + 3), titles[ti], font=fb, fill=(255, 235, 170))
                if ti == 0:
                    d.rectangle((x, y + TH - 24, x + TW - 1, y + TH - 1), fill=(0, 0, 0))
                    d.text((x + 6, y + TH - 22), f"{sc['family']}  {sc['scene'][:52]}", font=fs, fill=(235, 235, 235))
                else:
                    cat, txt = sc["outcome"][ti]
                    lab = txt.split(" - ")[0].split(", goal")[0]
                    if s_glob >= T - 1:
                        w = d.textlength(lab, font=fo)
                        d.rectangle((x + TW - w - 18, y + TH - 34, x + TW - 2, y + TH - 2), fill=OUT_RGB[cat])
                        d.text((x + TW - w - 10, y + TH - 32), lab, font=fo, fill=(255, 255, 255))
                    elif cb is not None and t <= R["flash"][ti]:
                        d.rectangle((x + 4, y + 30, x + 120, y + 56), fill=(200, 30, 30)); d.text((x + 10, y + 32), "CONTACT", font=fb, fill=(255, 255, 255))
                d.rectangle((x, y, x + TW - 1, y + TH - 1), outline=(40, 40, 40))
        p.stdin.write(np.asarray(page).tobytes())
    p.stdin.close(); p.wait()
    for R in rows:
        R["rr"].close()
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner-run", required=True); ap.add_argument("--oracle-run", required=True)
    ap.add_argument("--scenes", required=True); ap.add_argument("--xml", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=2); ap.add_argument("--pick", nargs="*"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    Pr, Or = Path(a.planner_run), Path(a.oracle_run)
    perP = json.load(open(Pr / "per_scene_scored.json")); perO = json.load(open(Or / "per_scene_scored.json"))
    RP, RO = np.load(Pr / "rollouts.npz"), np.load(Or / "rollouts.npz"); PL, PO = np.load(Pr / "plans.npz"), np.load(Or / "plans.npz")
    rows = {json.loads(l)["scene"]: json.loads(l) for l in open(a.scenes) if l.strip()}
    namesP, namesO = list(RP["scenes"]), list(RO["scenes"])
    info = {}
    for sid, r in rows.items():
        s = next(json.loads(l) for l in open(Path(r["folder"]) / "scenes.jsonl") if json.loads(l)["scene"] == sid)
        info[sid] = dict(boxes=s["boxes"], family=r["family"], window=s["window"], folder=r["folder"])
    M_of = lambda sid: np.load(Path(info[sid]["folder"]) / "motions" / f"{info[sid]['window']}.npz")["M"].astype(np.float64)  # noqa: E731
    # ---- scene choice: per family, rank by arm gesture size in M (sum of arm-joint std); one planner-clean and one not
    if a.pick:
        pick = a.pick
    else:
        pick = []
        fams = []
        for r in perP:
            if r["family"] not in fams:
                fams.append(r["family"])
        for f in fams:
            cand = sorted([r for r in perP if r["family"] == f], key=lambda r: -float(M_of(r["scene"])[:, ARM].std(0).sum()))
            cl = [r["scene"] for r in cand if r["clean_c4"]]; bad = [r["scene"] for r in cand if not r["clean_c4"]]
            ch = ([cl[0]] if cl else []) + ([bad[0]] if bad else [])
            ch += [r["scene"] for r in cand if r["scene"] not in ch][: a.per_family - len(ch)]
            pick += ch[: a.per_family]
    kin = Kin(a.xml)
    sc_all, metrics = [], {"human": [], "oracle": [], "planner": [], "planner_reference": []}
    jumps, lags, fits = [], [], []
    for sid in pick:
        kp, ko = namesP.index(sid), namesO.index(sid); rp, ro = perP[kp], perO[ko]
        M = M_of(sid)
        Tp, To = int(rp["steps"]), int(ro["steps"])
        qp = RP["qpos"][:Tp, kp].astype(np.float64); qo = RO["qpos"][:To, ko].astype(np.float64)
        ref = rebuild_reference(PL, kp, M, Tp)
        # frame offset between step index and the reference frame the tracker saw (checked against the recorded root)
        rr = RP["ref_root"][:Tp, kp].astype(np.float64)
        err = {dd: float(np.median(np.linalg.norm(ref[np.arange(Tp) + dd, :3] - rr, axis=-1))) for dd in (0, 1, 2)}
        d_pl = min(err, key=err.get); fits.append(err[d_pl])
        ro_ref = RO["ref_root"][:To, ko].astype(np.float64)
        erro = {dd: float(np.median(np.linalg.norm(M[np.minimum(np.arange(To) + dd, len(M) - 1), :3] - ro_ref, axis=-1))) for dd in (0, 1, 2)}
        d_or = min(erro, key=erro.get)
        Tm = min(len(M), Tp)
        sc_all.append(dict(scene=sid, family=info[sid]["family"], boxes=info[sid]["boxes"], goal=PL["goal_xy"][kp].tolist(),
                           human=M, oracle_q=qo, oracle_T=To, oracle_cb=PO["contact_box"][:, ko], planner_q=qp, planner_T=Tp,
                           planner_cb=PL["contact_box"][:, kp], planner_ref=ref, d_planner=d_pl, d_oracle=d_or,
                           outcome={1: outcome(ro), 2: outcome(rp)}))
        g = PL["goal_xy"][kp] - PL["start_xy"][kp]; cy = math.atan2(g[1], g[0])
        sc_all[-1].update(cdir=np.array([math.cos(cy), math.sin(cy)]), cam_az=math.degrees(cy) + 35.0,
                          cam_dist=float(np.clip(3.4 + 0.5 * np.linalg.norm(g), 3.8, 6.0)))
        seqs = dict(human=M, oracle=qo, planner=qp, planner_reference=ref[d_pl:d_pl + Tp])
        sc_all[-1]["feet"] = {k: kin.feet_pos(v) for k, v in seqs.items()}
        jumps.append(replan_jumps(ref, PL["step"], PL["active"][:, kp], Tp))
        # robot-vs-reference pelvis gap at the replans (the new chunk is planned from the robot, its key 0 is the old reference)
        lag = [float(np.linalg.norm(qp[int(s), :2] - ref[int(s), :2])) for s, ok in zip(PL["step"], PL["active"][:, kp]) if ok and int(s) < Tp]
        lags.append(100 * float(np.mean(lag)))
    # floor height of each ankle: 5th percentile over the oracle runs (simulated feet on the floor)
    # floor height of each ankle, per sequence type (5th percentile over the 16 scenes): each type's planted-foot height
    z0s = {k: np.array([np.percentile(np.concatenate([s["feet"][k][:, i, 2] for s in sc_all]), 5) for i in range(2)])
           for k in ("human", "oracle", "planner", "planner_reference")}
    per_scene = []
    for s in sc_all:
        row = dict(scene=s["scene"], family=s["family"], planner_outcome=s["outcome"][2][0], oracle_outcome=s["outcome"][1][0])
        for k, Q in dict(human=s["human"], oracle=s["oracle_q"], planner=s["planner_q"],
                         planner_reference=s["planner_ref"][s["d_planner"]:s["d_planner"] + s["planner_T"]]).items():
            m = motion_metrics(Q, s["feet"][k], z0s[k]); metrics[k].append(m); row[k] = m
        per_scene.append(row)
    agg = {k: {m: round(float(np.nanmedian([x[m] for x in v])), 3) for m in v[0]} for k, v in metrics.items()}
    jagg = {m: round(float(np.nanmean([j[m] for j in jumps])), 3) for m in jumps[0]}
    res = dict(scenes=pick, ankle_floor_z={k: v.round(4).tolist() for k, v in z0s.items()}, median_over_scenes=agg, replan_jumps_mean_over_scenes=jagg,
               robot_ref_gap_at_replan_cm_mean=round(float(np.mean(lags)), 2),
               reference_rebuild_fit_cm_median=round(100 * float(np.median(fits)), 3), per_scene=per_scene,
               per_scene_jumps=jumps)
    json.dump(res, open(out / "diag_metrics.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("per_scene")}, indent=1), flush=True)
    if a.no_video:
        return
    for s in sc_all:
        s.pop("feet")
    pages = [sc_all[i:i + 2] for i in range(0, len(sc_all), 2)]
    jobs = [dict(args=dict(xml=a.xml), scenes=pg, out=out / f"page{i:02d}.mp4", page=i + 1, npages=len(pages)) for i, pg in enumerate(pages)]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap(render_page, jobs):
            print("page", r, flush=True)
    lst = out / "pages.txt"; lst.write_text("".join(f"file '{j['out']}'\n" for j in jobs))
    ff = shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-movflags", "+faststart", str(out / "diagnostic_human_oracle_planner.mp4")], check=True)
    print("wrote", out / "diagnostic_human_oracle_planner.mp4", flush=True)


if __name__ == "__main__":
    main()
