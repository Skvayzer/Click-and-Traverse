#!/usr/bin/env python3
"""System videos of an e5_closed_loop.py run made with --save_plans: one clip per scene (1280x720, H.264 yuv420p, faststart,
real time at 30 fps, last frame held ~1 s), plus index.csv. Shown: the simulated robot (our 34.4 kg G1 meshes), the scene boxes
(semi-transparent, a touched box flashes red), the goal (green disc, 0.30 m = the C4 goal radius), the geodesic guide (blue,
on the floor), the look-ahead point (yellow), the chosen 2 s plan (green pelvis path + translucent ghost at the chunk end), the
other K-1 samples (thin pelvis paths, red when their predicted clearance < 0), the robot's own pelvis trail (grey).

  MUJOCO_GL=egl python tools/e5v_render.py --run OUT/NAME --scenes test200.jsonl --xml g1_training_cluster.xml \
      --out VIDEOS/v0.30 --speed 0.30 [--workers 6] [--only SCENE ...] [--tile]
--tile: 960x510 clips made to be shown at half size in the 4x4 montage (tools/e5v_montage.py): thicker lines, a stronger
ghost, only time / contact / outcome as text (scene id, outcome chip and legend are drawn by the montage).
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
W, H, FPS = 1280, 720, 30
LW = 1.0          # line-width scale (--tile: 2.2)
ROLE_RGBA = {"main": (0.95, 0.55, 0.20, 0.45), "support": (0.60, 0.45, 0.30, 0.40), "distractor": (0.50, 0.60, 0.75, 0.30),
             "wall": (0.60, 0.60, 0.60, 0.10)}
OUT_RGB = {"CLEAN": (40, 170, 70), "CONTACT": (215, 40, 40), "TIMEOUT": (230, 140, 20), "FALL": (130, 60, 170)}


def outcome(r, dt=0.02):
    """(category, text) from a per_scene record (C4-clean definition of e5_closed_loop.py)."""
    if r["clean_c4"]:
        return "CLEAN", f"CLEAN - goal reached at {r['goal_step'] * dt:.1f} s, no contact"
    if r["contact"]:
        t = f"CONTACT at {r['first_contact_step'] * dt:.1f} s" + (" (hand)" if r["hand_contact"] else "")
        if r["failed"]:
            t += f", then {'fall' if r['fall'] else 'tracker failure'} at {r['fail_step'] * dt:.1f} s"
        elif r["goal_c4"]:
            t += f", goal reached at {r['goal_step'] * dt:.1f} s"
        return "CONTACT", t
    if r["failed"]:
        return "FALL", (f"FALL at {r['fail_step'] * dt:.1f} s" if r["fall"] else f"FALL / tracker failure at {r['fail_step'] * dt:.1f} s")
    return "TIMEOUT", "TIMEOUT - goal not reached in 20 s, no contact"


def build_model(xml, boxes, goal):
    import mujoco
    root = ET.fromstring(open(xml).read())
    for tag in ("actuator", "sensor", "contact", "keyframe"):
        for el in root.findall(tag):
            root.remove(el)
    wb = root.find("worldbody")
    for el in list(wb):
        if el.tag == "body" and el.get("name") == "debug_axis":
            wb.remove(el)
        if el.tag == "light":
            wb.remove(el)
    ET.SubElement(wb, "light", name="sun", directional="true", pos="0 0 6", dir="-0.3 0.4 -1", diffuse="0.55 0.55 0.55",
                  specular="0.1 0.1 0.1", castshadow="true")
    asset = root.find("asset")
    for t in asset.findall("texture"):
        if t.get("name") == "groundplane":
            t.set("rgb1", "0.93 0.93 0.93"); t.set("rgb2", "0.86 0.86 0.86"); t.set("markrgb", "0.6 0.6 0.6")
        if t.get("type") == "skybox":
            t.set("rgb1", "0.97 0.98 1.0"); t.set("rgb2", "0.80 0.85 0.92")
    for m in asset.findall("material"):
        if m.get("name") == "groundplane":
            m.set("texrepeat", "1 1")    # texuniform: 1 m checker
    for j, b in enumerate(boxes):
        y = float(b.get("yaw", 0.0))
        ET.SubElement(wb, "geom", name=f"cos_box_{j}", type="box", size=" ".join(f"{v:.4f}" for v in b["half"]),
                      pos=" ".join(f"{v:.4f}" for v in b["center"]), quat=f"{math.cos(y / 2):.6f} 0 0 {math.sin(y / 2):.6f}",
                      rgba=" ".join(f"{v:.3f}" for v in ROLE_RGBA.get(b.get("role"), (0.6, 0.6, 0.6, 0.4))),
                      contype="0", conaffinity="0", group="1")
    ET.SubElement(wb, "geom", name="goal_disc", type="cylinder", size="0.30 0.004", pos=f"{goal[0]:.4f} {goal[1]:.4f} 0.005",
                  rgba="0.15 0.8 0.3 0.45", contype="0", conaffinity="0", group="1")
    ET.SubElement(wb, "geom", name="goal_pole", type="cylinder", size="0.015 0.5", pos=f"{goal[0]:.4f} {goal[1]:.4f} 0.5",
                  rgba="0.15 0.7 0.3 0.8", contype="0", conaffinity="0", group="1")
    def child(parent, tag):
        el = parent.find(tag)
        return ET.SubElement(parent, tag) if el is None else el
    vis = child(root, "visual")
    g = child(vis, "global")
    g.set("offwidth", str(W)); g.set("offheight", str(H))
    q = child(vis, "quality")
    q.set("shadowsize", "4096")
    hl = vis.find("headlight")
    if hl is not None:
        hl.set("diffuse", "0.55 0.55 0.55"); hl.set("ambient", "0.35 0.35 0.35"); hl.set("specular", "0.1 0.1 0.1")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def add_line(scene, mujoco, pts, rgba, width):
    for a, b in zip(pts[:-1], pts[1:]):
        if scene.ngeom >= scene.maxgeom - 1 or np.linalg.norm(b - a) < 1e-4:
            continue
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, np.float64), np.asarray(b, np.float64))
        g.matid = -1
        scene.ngeom += 1


def add_sphere(scene, mujoco, p, r, rgba):
    if scene.ngeom >= scene.maxgeom - 1:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]), np.asarray(p, np.float64), np.eye(3).ravel(),
                        np.asarray(rgba, np.float32))
    g.matid = -1
    scene.ngeom += 1


def add_ghost(scene, model, data, mujoco, opt, pert, q, rgba):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    n0 = scene.ngeom
    mujoco.mjv_addGeoms(model, data, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
    for i in range(n0, scene.ngeom):
        scene.geoms[i].rgba[:] = rgba
        scene.geoms[i].matid = -1


class Writer:
    def __init__(self, path, crf=23):
        ff = shutil.which("ffmpeg")
        if ff is None:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        self.p = subprocess.Popen([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                                   "-threads", "2", "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", str(path)],
                                  stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError("ffmpeg failed")


def fonts(tile=False):
    from PIL import ImageFont
    try:
        if tile:
            return (ImageFont.truetype("DejaVuSans-Bold.ttf", 30), ImageFont.truetype("DejaVuSans-Bold.ttf", 34),
                    ImageFont.truetype("DejaVuSans-Bold.ttf", 44), ImageFont.truetype("DejaVuSans.ttf", 16))
        return (ImageFont.truetype("DejaVuSans.ttf", 20), ImageFont.truetype("DejaVuSans-Bold.ttf", 22),
                ImageFont.truetype("DejaVuSans-Bold.ttf", 34), ImageFont.truetype("DejaVuSans.ttf", 16))
    except OSError:
        f = ImageFont.load_default()
        return f, f, f, f


def text_block(d, x, y, lines, font, fill=(255, 255, 255), bg=(0, 0, 0, 170)):
    for t in lines:
        box = d.textbbox((x, y), t, font=font)
        d.rectangle((box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4), fill=bg)
        d.text((x, y), t, font=font, fill=fill)
        y = box[3] + 9
    return y


def render_scene(job):
    import mujoco
    from PIL import Image, ImageDraw
    global W, H, LW
    k, rec, sc, a = job["k"], job["rec"], job["scene"], job["args"]
    tile = a.get("tile", False)
    if tile:
        W, H, LW = 960, 510, 2.2
    R = np.load(Path(a["run"]) / "rollouts.npz"); PL = np.load(Path(a["run"]) / "plans.npz")
    q = R["qpos"][:, k].astype(np.float64)
    T = int(rec["steps"]); T = min(T, len(q))
    goal, start = PL["goal_xy"][k].astype(np.float64), PL["start_xy"][k].astype(np.float64)
    go = PL["guide_off"]; guide = PL["guide_xy"][go[k]:go[k + 1]].astype(np.float64)
    cb = PL["contact_box"][:, k]
    has_plan = "step" in PL.files
    if has_plan:
        kq, best, clear, P, act = PL["kq"][:, k], PL["best"][:, k], PL["clear"][:, k], PL["P"][:, k], PL["active"][:, k]
        rsteps = PL["step"]
    model = build_model(a["xml"], sc["boxes"], goal)
    assert model.nq == q.shape[1], (model.nq, q.shape)
    data, gdata = mujoco.MjData(model), mujoco.MjData(model)
    box_g = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"cos_box_{j}") for j in range(len(sc["boxes"]))]
    base_rgba = model.geom_rgba[box_g].copy() if box_g else None
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[1] = opt.geomgroup[2] = 1
    pert = mujoco.MjvPerturb()
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    chord = goal - start; cyaw = math.atan2(chord[1], chord[0]) if np.linalg.norm(chord) > 1e-6 else 0.0
    cdir = np.array([math.cos(cyaw), math.sin(cyaw)])
    ext = np.concatenate([np.array([b["center"][:2] for b in sc["boxes"] if b.get("role") != "wall"] or [start]), [start, goal]])
    span = float(np.ptp(ext, 0).max()) if len(ext) > 1 else 2.0
    cam.distance = float(np.clip(3.4 + 0.55 * span, 3.9, 7.0)); cam.elevation = -36.0; cam.azimuth = math.degrees(cyaw) + 35.0
    f1, fb, fbig, fs = fonts(tile)
    cat, otext = outcome(rec)
    out = Path(a["out"]) / f"{sc['family']}" / f"{rec['scene']}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    wr = Writer(out)
    nf = int(math.ceil(T * 0.02 * FPS)); hold = FPS + FPS // 5
    seq = [min(int(round(i * 50 / FPS)), T - 1) for i in range(nf)] + [T - 1] * hold
    look = np.array([q[0, 0], q[0, 1]]) + 0.5 * cdir
    flash_until, hit = -1, -1
    dt_rep = int(rsteps[1] - rsteps[0]) if has_plan and len(rsteps) > 1 else 50
    poster = None
    with mujoco.Renderer(model, width=W, height=H) as rr:
        for i, t in enumerate(seq):
            final = i >= nf
            data.qpos[:] = q[t]; mujoco.mj_forward(model, data)
            # touched box flashes red (0.3 s after each contact step)
            if cb[t] >= 0:
                flash_until = t + 15; hit = int(cb[t])
            if box_g:
                model.geom_rgba[box_g] = base_rgba
                if t <= flash_until and 0 <= hit < len(box_g):
                    model.geom_rgba[box_g[hit]] = (0.95, 0.1, 0.1, 0.75)
            target = q[t, :2] + 0.6 * cdir
            look = target if i == 0 else 0.93 * look + 0.07 * target
            cam.lookat[:] = [look[0], look[1], 0.55]
            rr.update_scene(data, camera=cam, scene_option=opt)
            scn = rr.scene
            add_line(scn, mujoco, np.c_[guide, np.full(len(guide), 0.012)], (0.15, 0.35, 0.95, 0.9), 0.012 * LW)
            trail = q[: t + 1: 5, :3].copy(); trail[:, 2] = 0.02
            if len(trail) > 1:
                add_line(scn, mujoco, trail, (0.25, 0.25, 0.25, 0.8), 0.008 * LW)
            r_i, cl_best = None, None
            if has_plan:
                r_i = min(t // dt_rep, len(rsteps) - 1)
                while r_i > 0 and not act[r_i]:          # after the goal no new plans: keep the last active one
                    r_i -= 1
                if act[r_i]:
                    b = int(best[r_i])
                    for j in range(kq.shape[1]):
                        if j == b:
                            continue
                        pth = kq[r_i, j, :, :3].astype(np.float64)
                        col = (0.9, 0.1, 0.1, 0.95) if clear[r_i, j] < 0 else (0.15, 0.25, 0.55, 0.85)
                        add_line(scn, mujoco, pth, col, 0.010 * LW)
                    pth = kq[r_i, b, :, :3].astype(np.float64)
                    add_line(scn, mujoco, pth, (0.1, 0.8, 0.25, 0.95), 0.018 * LW)
                    add_ghost(scn, model, gdata, mujoco, opt, pert, kq[r_i, b, -1].astype(np.float64), (0.2, 0.85, 0.35, 0.40 if tile else 0.28))
                    add_sphere(scn, mujoco, [P[r_i, 0], P[r_i, 1], 0.04], 0.05 * (1.6 if tile else 1.0), (1.0, 0.85, 0.1, 0.95))
                    cl_best = float(clear[r_i, b])
            img = rr.render().copy()
            im = Image.fromarray(img).convert("RGBA"); ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
            sid = rec["scene"]
            if tile:
                lines = [f"t = {t * 0.02:4.1f} s" + (f"   plan clr {100 * cl_best:+.0f} cm" if cl_best is not None else "")]
            else:
                lines = [f"Unseen COS test scene  |  {sc['family']}  |  {sid}",
                         f"speed {a['speed']:.2f} m/s   t = {t * 0.02:5.2f} s" +
                         (f"   replan {r_i + 1}   chosen plan clearance {100 * cl_best:+.0f} cm" if cl_best is not None else "")]
            y = text_block(d, 12, 10, lines, f1)
            if not final and t <= flash_until:
                text_block(d, 12, y + 2, ["CONTACT"], fb, fill=(255, 255, 255), bg=(200, 30, 30, 220))
            if not tile:
                leg = ["green: chosen 2 s plan (ghost = its end pose)   thin: other samples (red = predicted collision)",
                       "blue: geodesic guide   yellow: look-ahead point   green disc: goal (0.30 m)   grey: pelvis trail"]
                text_block(d, 14, H - 64, leg, fs, fill=(255, 240, 200), bg=(0, 0, 0, 150))
            if final:
                ot = otext.split(" - ")[0].split(",")[0] if tile else otext
                box = d.textbbox((0, 0), ot, font=fbig); wt = box[2] - box[0]
                x0 = (W - wt) // 2; y0 = H - 90 if tile else 92
                d.rectangle((x0 - 18, y0 - 8, x0 + wt + 18, y0 + (box[3] - box[1]) + 18), fill=OUT_RGB[cat] + (230,))
                d.text((x0, y0), ot, font=fbig, fill=(255, 255, 255))
            frame = np.asarray(Image.alpha_composite(im, ov).convert("RGB"))
            wr.write(frame)
            if final and poster is None:
                poster = frame
    wr.close()
    Image.fromarray(poster).save(out.with_suffix(".jpg"), quality=85)
    return dict(scene=rec["scene"], family=sc["family"], speed=a["speed"], outcome=cat, outcome_text=otext,
                time_to_goal_s=rec["time_to_goal_s"] if rec["goal_c4"] else "",
                first_contact_s=round(rec["first_contact_step"] * 0.02, 2) if rec["contact"] else "",
                min_clear_cm=round(100 * rec["min_clear_m"], 1) if "min_clear_m" in rec else "",
                min_hand_clear_cm=round(100 * rec["min_hand_clear_m"], 1) if "min_hand_clear_m" in rec else "",
                clip=str(out.relative_to(Path(a["out"]))), duration_s=round(len(seq) / FPS, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--scenes", required=True); ap.add_argument("--xml", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--speed", type=float, required=True)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--only", nargs="*")
    ap.add_argument("--tile", action="store_true", help="960x510 clips for the 4x4 montage")
    a = ap.parse_args()
    run = Path(a.run)
    pf = run / "per_scene_scored.json"
    per = json.load(open(pf if pf.exists() else run / "per_scene.json"))
    rows = {json.loads(l)["scene"]: json.loads(l) for l in open(a.scenes) if l.strip()}
    scenes = {}
    for folder in {r["folder"] for r in rows.values()}:
        for l in open(Path(folder) / "scenes.jsonl"):
            s = json.loads(l)
            if s["scene"] in rows:
                scenes[s["scene"]] = dict(boxes=s["boxes"], family=rows[s["scene"]]["family"])
    args = dict(run=str(run), xml=a.xml, out=a.out, speed=a.speed, tile=a.tile)
    jobs = [dict(k=k, rec=r, scene=scenes[r["scene"]], args=args) for k, r in enumerate(per) if not a.only or r["scene"] in a.only]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.workers) as pool:
            res = []
            for i, r in enumerate(pool.imap(render_scene, jobs)):
                res.append(r); print(f"{i + 1}/{len(jobs)} {r['scene']} {r['outcome']}", flush=True)
    else:
        res = [render_scene(j) for j in jobs]
    fields = list(res[0].keys())
    name = "index.csv" if not a.only else "index_only.csv"
    with open(Path(a.out) / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(res)
    print("wrote", len(res), "clips")


if __name__ == "__main__":
    main()
