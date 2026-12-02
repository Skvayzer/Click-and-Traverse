#!/usr/bin/env python3
"""One video of a whole scene set: a title card with the run's numbers, then 4x4 pages of tile clips (e5v_render.py --tile)
grouped by family (page title = family + page number; each tile labelled with its scene id and final outcome), concatenated
into one 1920x1080 H.264 (yuv420p, faststart, 30 fps) MP4.

  python tools/e5v_montage.py --clips VIDEOS/v0.30 --table OUT/NAME/table.json --out all.mp4 --speed 0.30 \
      [--ref-table OUT/OTHER/table.json --ref-label "0.15 m/s"] [--title "..."] [--note "..."]
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PW, PH, TOP, TW, TH, FPS = 1920, 1080, 60, 480, 255, 30
OUT_RGB = {"CLEAN": (40, 170, 70), "CONTACT": (215, 40, 40), "TIMEOUT": (230, 140, 20), "FALL": (130, 60, 170)}


def font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def ffmpeg():
    """imageio-ffmpeg's static 7.x first: the system ffmpeg on the cluster nodes segfaults on the 16-input xstack graph."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-r", str(FPS), "-profile:v", "high",
       "-g", str(2 * FPS), "-an"]


def short_outcome(r):
    c = r["outcome"]
    if c == "CLEAN":
        return f"CLEAN {float(r['time_to_goal_s']):.1f} s"
    if c == "CONTACT":
        return f"CONTACT {float(r['first_contact_s']):.1f} s" + (" (hand)" if "(hand)" in r["outcome_text"] else "")
    return c


def page_overlay(path, title, legend, tiles):
    img = Image.new("RGBA", (PW, PH), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
    d.rectangle((0, 0, PW, TOP), fill=(20, 22, 28, 255))
    d.text((14, 6), title, font=font(24, True), fill=(255, 255, 255))
    d.text((14, 36), legend, font=font(15), fill=(255, 235, 180))
    fs, fb = font(14), font(15, True)
    for i, r in enumerate(tiles):
        x, y = (i % 4) * TW, TOP + (i // 4) * TH
        d.rectangle((x, y, x + TW - 1, y + TH - 1), outline=(30, 30, 30, 255), width=1)
        if r is None:
            continue
        sy = y + TH - 22
        d.rectangle((x + 1, sy, x + TW - 2, y + TH - 2), fill=(0, 0, 0, 175))
        d.text((x + 6, sy + 3), r["scene"][:46], font=fs, fill=(235, 235, 235))
        lab = short_outcome(r); bw = d.textbbox((0, 0), lab, font=fb)[2]
        d.rectangle((x + TW - bw - 14, sy + 1, x + TW - 3, y + TH - 3), fill=OUT_RGB[r["outcome"]] + (255,))
        d.text((x + TW - bw - 8, sy + 2), lab, font=fb, fill=(255, 255, 255))
    img.save(path)


def page_video(clips_dir, tiles, overlay, out, tmp):
    durs = [float(r["duration_s"]) for r in tiles if r is not None]
    D = max(durs)
    cmd = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y"]
    for r in tiles:
        if r is not None:
            cmd += ["-threads", "1", "-i", str(Path(clips_dir) / r["clip"])]
    cmd += ["-loop", "1", "-i", str(overlay)]
    fl, labels, n_in = [], [], 0
    for i, r in enumerate(tiles):
        if r is None:
            fl.append(f"color=c=0x2a2a2e:s={TW}x{TH}:r={FPS}:d={D:.3f}[v{i}]")
        else:
            fl.append(f"[{n_in}:v]scale={TW}:{TH}:flags=area,fps={FPS},tpad=stop_mode=clone:stop_duration={D + 1:.3f},"
                      f"trim=duration={D:.3f},setpts=PTS-STARTPTS[v{i}]")
            n_in += 1
        labels.append(f"[v{i}]")
    layout = "|".join(f"{(i % 4) * TW}_{(i // 4) * TH}" for i in range(16))
    fl.append("".join(labels) + f"xstack=inputs=16:layout={layout}[g]")
    fl.append(f"[g]pad={PW}:{PH}:0:{TOP}:color=0x14161c[p]")
    fl.append(f"[p][{n_in}:v]overlay=0:0:shortest=1,format=yuv420p[o]")
    cmd += ["-filter_complex_threads", "4", "-filter_complex", ";".join(fl), "-map", "[o]", "-t", f"{D:.3f}"] + ENC \
        + ["-threads", "6", str(out)]
    subprocess.run(cmd, check=True)
    return D


def card_video(png, secs, out):
    subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-framerate", str(FPS), "-i", str(png),
                    "-t", f"{secs}", "-vf", "format=yuv420p"] + ENC + [str(out)], check=True)


def wrap(d, text, fnt, width=1740):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=fnt) > width and cur:
            lines.append(cur); cur = w
        else:
            cur = t
    return lines + ([cur] if cur else [])


def pct(x):
    return f"{100 * x:.1f}"


def title_card(path, a, tab, ref, fam_order):
    img = Image.new("RGB", (PW, PH), (20, 22, 28)); d = ImageDraw.Draw(img)
    y = 70
    d.text((90, y), a.title, font=font(46, True), fill=(255, 255, 255)); y += 80
    for para in a.note.split("|"):
        for line in wrap(d, para.strip(), font(24)):
            d.text((90, y), line, font=font(24), fill=(210, 215, 225)); y += 34
    y += 30
    al = tab["all"]; ci = al["clean_c4_ci95"]
    d.text((90, y), f"This video: {a.speed:.2f} m/s, {al['n']} scenes.   C4-clean {pct(al['clean_c4'])} % "
                    f"[{pct(ci[0])}, {pct(ci[1])}]", font=font(30, True), fill=(255, 235, 170)); y += 46
    d.text((90, y), f"goal {pct(al['goal_c4'])} %   contact {pct(al['contact'])} %   hand contact {pct(al['hand_contact'])} %   "
                    f"fall / tracker failure {pct(al['failed'])} %   timeout {pct(al['timeout_no_goal'])} %", font=font(26),
           fill=(255, 235, 170)); y += 46
    if ref is not None:
        r = ref["all"]; c2 = r["clean_c4_ci95"]
        d.text((90, y), f"Same system at {a.ref_label}: C4-clean {pct(r['clean_c4'])} % [{pct(c2[0])}, {pct(c2[1])}]   goal "
                        f"{pct(r['goal_c4'])} %   contact {pct(r['contact'])} %", font=font(24), fill=(210, 215, 225)); y += 40
    if a.ref_note:
        for line in wrap(d, a.ref_note, font(24)):
            d.text((90, y), line, font=font(24), fill=(210, 215, 225)); y += 36
    y += 24
    d.text((90, y), "Per family (this video):", font=font(24, True), fill=(255, 255, 255)); y += 40
    for f in fam_order:
        if f not in tab:
            continue
        b = tab[f]
        d.text((120, y), f"{f:<12s}", font=font(24), fill=(255, 255, 255))
        d.text((380, y), f"n = {b['n']:3d}    clean {pct(b['clean_c4']):>5s} %    contact {pct(b['contact']):>5s} %    "
                         f"goal {pct(b['goal_c4']):>5s} %    fall {pct(b['failed']):>5s} %", font=font(24), fill=(220, 225, 235))
        y += 36
    y += 30
    for line in ("Each page: 16 scenes of one family, real time. Tile label: scene id and final outcome (time of goal / first contact).",
                 "green: chosen 2 s plan, ghost = its end pose   thin lines: the other 3 samples (red = predicted collision)",
                 "blue: geodesic guide   yellow: look-ahead point   green disc: goal (0.30 m)   grey: pelvis trail   red box: touched"):
        d.text((90, y), line, font=font(22), fill=(255, 235, 180)); y += 34
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True); ap.add_argument("--table", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, required=True)
    ap.add_argument("--ref-table"); ap.add_argument("--ref-label", default="")
    ap.add_argument("--ref-note", default="")
    ap.add_argument("--title", default="Closed-loop planner + tracker on 200 unseen COS test scenes")
    ap.add_argument("--note", default="")
    ap.add_argument("--card-s", type=float, default=8.0)
    ap.add_argument("--keep", help="also keep the page videos here")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(Path(a.clips) / "index.csv")))
    tab = json.load(open(a.table)); ref = json.load(open(a.ref_table)) if a.ref_table else None
    fams = []
    for r in rows:
        if r["family"] not in fams:
            fams.append(r["family"])
    tmp = Path(tempfile.mkdtemp(prefix="e5v_mont_", dir=os.environ.get("TMPDIR")))
    segs = []
    title_card(tmp / "card.png", a, tab, ref, fams)
    card_video(tmp / "card.png", a.card_s, tmp / "s000.mp4"); segs.append(tmp / "s000.mp4")
    legend = ("green: chosen 2 s plan + ghost at its end   thin: other samples (red = predicted collision)   blue: geodesic guide   "
              "yellow: look-ahead   green disc: goal")
    total = a.card_s; pages = []
    for f in fams:
        fr = [r for r in rows if r["family"] == f]
        npg = (len(fr) + 15) // 16
        for p in range(npg):
            tiles = fr[16 * p: 16 * p + 16]
            ncl = sum(r["outcome"] == "CLEAN" for r in tiles)
            title = (f"{f}  -  page {p + 1} of {npg}   |   {a.speed:.2f} m/s   |   scenes {16 * p + 1}-{16 * p + len(tiles)} of "
                     f"{len(fr)}   |   clean on this page: {ncl}/{len(tiles)}")
            tiles = tiles + [None] * (16 - len(tiles))
            ov = tmp / f"ov{len(segs):03d}.png"; page_overlay(ov, title, legend, tiles)
            out = tmp / f"s{len(segs):03d}.mp4"
            D = page_video(a.clips, tiles, ov, out, tmp)
            segs.append(out); pages.append(dict(family=f, page=p + 1, start_s=round(total, 1), dur_s=round(D, 1))); total += D
            print(f"page {f} {p + 1}/{npg} {D:.1f} s", flush=True)
            if a.keep:
                Path(a.keep).mkdir(parents=True, exist_ok=True)
                shutil.copy(ov, Path(a.keep) / f"{f}_p{p + 1}.png")
    lst = tmp / "list.txt"; lst.write_text("".join(f"file '{s}'\n" for s in segs))
    subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-movflags", "+faststart", a.out], check=True)
    json.dump(pages, open(Path(a.out).with_suffix(".chapters.json"), "w"), indent=1)
    print("wrote", a.out, f"{total:.0f} s", flush=True)


if __name__ == "__main__":
    main()
