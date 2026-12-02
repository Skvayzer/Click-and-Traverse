#!/usr/bin/env python3
"""Self-contained three.js viewer (one HTML file, embedded JSON) of old COS vs new PF-inverse scenes.

  python scripts/pf_html.py --results RUN/results.jsonl --set SET.jsonl --windows w1,w2,... --out viewer.html

Per window: the G1 proxy body of M (35 primitives, 25 Hz), the lazier counterfactual ghost with the largest excursion
(its relaxed parts, at the frames where it deviates), old boxes (best old scene), new boxes, the stage-1 field sources
(voxel centres, weight), and the per-counterfactual block table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import pf_viz as V  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


def r3(x):
    return [round(float(v), 3) for v in np.ravel(x)]


def shape_table(G):
    c = G.compiled
    kind = {}
    for k, idx in c["indices"].items():
        for s in np.asarray(idx).tolist():
            kind[s] = k
    out = []
    for s in range(G.n_shapes):
        k = kind[s]
        if k == "capsule":
            out.append(dict(k="c", r=round(float(c["radii"][s]), 4)))
        elif k == "box":
            out.append(dict(k="b", h=r3(np.asarray(c["half_sizes"][s]))))
        else:
            out.append(dict(k="s", r=round(float(c["radii"][s]), 4)))
    return out, kind


def frame_flat(world, t, shapes, kind):
    f = []
    for s in shapes:
        k = kind[s]
        if k == "capsule":
            f += r3(world["endpoints"][t, s])
        elif k == "box":
            f += r3(world["centers"][t, s]) + r3(Rotation.from_matrix(world["rotations"][t, s]).as_quat())
        else:
            f += r3(world["centers"][t, s])
    return f


def boxes_json(boxes):
    return [dict(c=r3(b["center"]), h=r3(b["half"]), yaw=round(float(b.get("yaw", 0.)), 4), role=b.get("role", "main"),
                 kind=b.get("kind", "")) for b in boxes or []]


def window_json(rec, w, old, kind, stride=2):
    import torch
    G, _, _ = V.env()
    r = V.rerun(w)
    ctx = r["ctx"]
    to_np = lambda d: {k: (v.numpy() if hasattr(v, "numpy") else np.asarray(v)) for k, v in d.items()}
    wM = to_np(G.primitives(torch.as_tensor(ctx.M, dtype=torch.float32))[0])
    frames = list(range(0, len(ctx.M), stride))
    allS = list(range(G.n_shapes))
    M = [frame_flat(wM, t, allS, kind) for t in frames]
    ghosts = []
    reg = [q for q in ctx.sig if q["kind"] == "regional"]
    picks = sorted(reg, key=lambda q: -q["e"])[:2] or sorted(ctx.sig, key=lambda q: -q["e"])[:1]
    for q in picks:
        wq = to_np(q["world"]); shapes = np.where(q["part"])[0].tolist()
        fr = [frame_flat(wq, t, shapes, kind) if q["dev_mask"][t].any() else None for t in frames]
        ghosts.append(dict(name=q["name"], region=q["region"], label=V.REG_NAME.get(q["region"], q["region"]),
                           color=V.REG_COL.get(q["region"], "#8a8a8a"), shapes=shapes, frames=fr))
    src = []
    if r["s1"] is not None:
        s1 = r["s1"]; act = s1["w"] > 1e-6
        if act.any():
            cen = ctx.grid.center_of(s1["C"][act]); wt = s1["w"][act] / s1["w"][act].max()
            src = [r3(c) + [round(float(x), 3)] for c, x in zip(cen, wt)]
    olds = rec.get("old") or []
    blocks = []
    best = None
    if olds:
        best = max(olds, key=lambda o: sum(b["blocked"] for b in (o.get("block") or {}).values()))
    for c in rec["cf"]:
        if not c["sig"]:
            continue
        nb = (rec.get("pf") or {}).get("block", {}).get(c["name"], {}).get("blocked")
        ob = sum(bool((o.get("block") or {}).get(c["name"], {}).get("blocked")) for o in olds) if olds else None
        blocks.append(dict(name=c["name"], label=V.REG_NAME.get(c["region"], c["region"]), region=c["region"],
                           dev=round(c["dev"], 2), old=None if ob is None else f"{ob}/{len(olds)}",
                           new=None if nb is None else bool(nb)))
    D = ctx.Ds[ctx.k_star]
    return dict(id=w["window"], group=w["group"], family=w["family"], status=rec["status"], dt=0.02 * stride,
                M=M, pelvis=[r3(ctx.M[t, :3]) for t in frames], dpath=[r3(D[t, :3]) for t in frames],
                ghosts=ghosts, old_boxes=boxes_json(old["boxes"] if old else []), new_boxes=boxes_json(r["boxes"]),
                sources=src, blocks=blocks, old_scene=(best or {}).get("scene"),
                old_kinds=(old or {}).get("kinds"), seconds=round(rec.get("seconds", 0.), 1),
                m_clear=(rec.get("pf") or {}).get("m_clear"))


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Obstacle Field Viewer</title>
<style>
:root {
  color-scheme: light;
  --surface: #ffffff; --plane: #f9f9f9; --ink: #191919; --ink2: #666666; --grid: #e7e7e7; --border: rgba(11,11,11,0.10);
  --old: #ec4647; --new: #191919; --field: #008a17; --body: #7a7a7a; --accent: #257de0;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --surface: #191919; --plane: #0b0b0b; --ink: #efefef; --ink2: #9c9c9c; --grid: #303030; --border: rgba(255,255,255,0.10);
    --old: #eb6263; --new: #efefef; --field: #0aac23; --body: #9a9a9a; --accent: #338ced;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface: #191919; --plane: #0b0b0b; --ink: #efefef; --ink2: #9c9c9c; --grid: #303030; --border: rgba(255,255,255,0.10);
  --old: #eb6263; --new: #efefef; --field: #0aac23; --body: #9a9a9a; --accent: #338ced;
}
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: var(--plane); color: var(--ink);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
.app { display: grid; grid-template-columns: 1fr 340px; height: 100vh; }
.view { position: relative; min-height: 360px; }
.view canvas { display: block; width: 100%; height: 100%; }
.legend { position: absolute; left: 12px; top: 12px; background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; font-size: 12px; color: var(--ink2); max-width: calc(100% - 24px); }
.legend span.sw { display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: -2px; margin-right: 4px; }
.panel { background: var(--surface); border-left: 1px solid var(--border); padding: 16px; overflow-y: auto; }
h1 { font-size: 17px; margin: 0 0 4px; }
.sub { color: var(--ink2); font-size: 12px; margin-bottom: 12px; }
label.row { display: flex; align-items: center; gap: 8px; margin: 4px 0; cursor: pointer; }
select, button, input[type=range] { width: 100%; font: inherit; color: var(--ink); }
select, button { background: var(--plane); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }
button { cursor: pointer; }
.controls { display: grid; grid-template-columns: 90px 1fr; gap: 8px; align-items: center; margin: 10px 0; }
table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; margin-top: 6px; }
th, td { text-align: left; padding: 4px 4px; border-bottom: 1px solid var(--grid); }
th { color: var(--ink2); font-weight: 600; }
.yes { color: var(--ink); font-weight: 600; } .no { color: var(--ink2); }
.note { color: var(--ink2); font-size: 12px; margin-top: 10px; }
.kv { font-size: 12px; color: var(--ink2); margin-top: 8px; }
@media (max-width: 760px) {
  .app { grid-template-columns: 1fr; grid-template-rows: 60vh auto; height: auto; }
  .panel { border-left: none; border-top: 1px solid var(--border); padding: 16px; }
  .view { height: 60vh; }
}
</style>
</head>
<body>
<div class="app">
  <div class="view" id="view">
    <div class="legend" id="legend"></div>
  </div>
  <div class="panel">
    <h1>Old vs new obstacles</h1>
    <div class="sub">Drag to orbit, scroll to zoom. Grey: the G1 proxy body of the human motion M. Coloured ghost: the
      lazier counterfactual body. A ghost that pokes into a box means the box explains that part of the manoeuvre.</div>
    <select id="win"></select>
    <div class="controls">
      <button id="play">Pause</button>
      <input type="range" id="t" min="0" max="1" value="0">
    </div>
    <label class="row"><input type="checkbox" id="showOld" checked> old COS boxes (red)</label>
    <label class="row"><input type="checkbox" id="showNew" checked> new PF boxes (dark)</label>
    <label class="row"><input type="checkbox" id="showSrc" checked> field sources (green, size = weight)</label>
    <label class="row"><input type="checkbox" id="showGhost" checked> counterfactual ghosts</label>
    <label class="row"><input type="checkbox" id="showTrail" checked> pelvis paths (M solid, D dashed)</label>
    <div class="kv" id="kv"></div>
    <table id="blocks"></table>
    <div class="note">Block marks: "old" = how many of the window's old scenes stop this counterfactual by more than
      3 cm; "new" = the new scene does. Only significant counterfactuals are listed.</div>
  </div>
</div>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById('data').textContent);
  const SH = DATA.shapes;
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const view = document.getElementById('view');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  view.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 100);
  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 0.9));
  const dl = new THREE.DirectionalLight(0xffffff, 0.6); dl.position.set(3, 6, 4); scene.add(dl);
  const world = new THREE.Group(); world.rotation.x = -Math.PI / 2; scene.add(world);   // data is z-up
  let grid = null;

  function themeColors() {
    scene.background = new THREE.Color(css('--plane') || '#f9f9f9');
    if (grid) world.remove(grid);
    grid = new THREE.GridHelper(12, 48, new THREE.Color(css('--grid')), new THREE.Color(css('--grid')));
    grid.rotation.x = Math.PI / 2; world.add(grid);
  }
  themeColors();
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { themeColors(); load(cur); });

  // body meshes (one per primitive), reused across windows
  function makeBody(shapes, color, opacity) {
    const mat = new THREE.MeshStandardMaterial({ color, transparent: opacity < 1, opacity, roughness: 0.8 });
    return shapes.map(s => {
      const d = SH[s]; let m;
      if (d.k === 'c') {
        const g = new THREE.Group();
        const cyl = new THREE.Mesh(new THREE.CylinderGeometry(d.r, d.r, 1, 14), mat);
        const a = new THREE.Mesh(new THREE.SphereGeometry(d.r, 14, 10), mat);
        const b = new THREE.Mesh(new THREE.SphereGeometry(d.r, 14, 10), mat);
        g.add(cyl, a, b); g.userData = { cyl, a, b }; m = g;
      } else if (d.k === 'b') {
        m = new THREE.Mesh(new THREE.BoxGeometry(2 * d.h[0], 2 * d.h[1], 2 * d.h[2]), mat);
      } else {
        m = new THREE.Mesh(new THREE.SphereGeometry(d.r, 16, 12), mat);
      }
      m.userData.shape = s; m.userData.kind = d.k; return m;
    });
  }
  const up = new THREE.Vector3(0, 1, 0), v0 = new THREE.Vector3(), v1 = new THREE.Vector3(), dv = new THREE.Vector3();
  function pose(meshes, flat) {
    let i = 0;
    for (const m of meshes) {
      const k = m.userData.kind;
      if (k === 'c') {
        v0.set(flat[i], flat[i + 1], flat[i + 2]); v1.set(flat[i + 3], flat[i + 4], flat[i + 5]); i += 6;
        const { cyl, a, b } = m.userData;
        a.position.copy(v0); b.position.copy(v1);
        dv.subVectors(v1, v0); const L = Math.max(dv.length(), 1e-4);
        cyl.position.addVectors(v0, v1).multiplyScalar(0.5); cyl.scale.set(1, L, 1);
        cyl.quaternion.setFromUnitVectors(up, dv.normalize());
      } else if (k === 'b') {
        m.position.set(flat[i], flat[i + 1], flat[i + 2]);
        m.quaternion.set(flat[i + 3], flat[i + 4], flat[i + 5], flat[i + 6]); i += 7;
      } else {
        m.position.set(flat[i], flat[i + 1], flat[i + 2]); i += 3;
      }
    }
  }
  const allShapes = SH.map((_, i) => i);
  let bodyGroup = null, ghostGroups = [], oldGroup = null, newGroup = null, srcGroup = null, trailGroup = null;
  let W = null, cur = 0, t = 0, playing = true, acc = 0;

  function boxMesh(b, color, opacity, dashed) {
    const g = new THREE.Group();
    const geo = new THREE.BoxGeometry(2 * b.h[0], 2 * b.h[1], 2 * b.h[2]);
    const fill = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color, transparent: true, opacity, depthWrite: false }));
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo),
      dashed ? new THREE.LineDashedMaterial({ color, dashSize: 0.05, gapSize: 0.03 }) : new THREE.LineBasicMaterial({ color }));
    if (dashed) edges.computeLineDistances();
    g.add(fill, edges);
    g.position.set(b.c[0], b.c[1], b.c[2]); g.rotation.z = b.yaw; return g;
  }
  function clear(g) { if (g) world.remove(g); }

  function load(k) {
    cur = k; W = DATA.windows[k];
    [bodyGroup, oldGroup, newGroup, srcGroup, trailGroup].forEach(clear); ghostGroups.forEach(g => clear(g.group));
    bodyGroup = new THREE.Group(); bodyGroup.userData.meshes = makeBody(allShapes, new THREE.Color(css('--body')), 0.95);
    bodyGroup.userData.meshes.forEach(m => bodyGroup.add(m)); world.add(bodyGroup);
    ghostGroups = W.ghosts.map(gh => {
      const g = new THREE.Group(); const meshes = makeBody(gh.shapes, new THREE.Color(gh.color), 0.45);
      meshes.forEach(m => g.add(m)); world.add(g); return { group: g, meshes, gh };
    });
    oldGroup = new THREE.Group();
    W.old_boxes.forEach(b => { if (b.role === 'main' || b.role === 'support') oldGroup.add(boxMesh(b, new THREE.Color(css('--old')), 0.16, true)); });
    world.add(oldGroup);
    newGroup = new THREE.Group();
    W.new_boxes.forEach(b => newGroup.add(boxMesh(b, new THREE.Color(css('--new')), 0.22, false)));
    world.add(newGroup);
    srcGroup = new THREE.Group();
    const sm = new THREE.MeshBasicMaterial({ color: new THREE.Color(css('--field')), transparent: true, opacity: 0.75 });
    W.sources.forEach(s => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.012 + 0.03 * Math.sqrt(s[3]), 10, 8), sm);
      m.position.set(s[0], s[1], s[2]); srcGroup.add(m);
    });
    world.add(srcGroup);
    trailGroup = new THREE.Group();
    const lineOf = (pts, dashed) => {
      const geo = new THREE.BufferGeometry().setFromPoints(pts.map(p => new THREE.Vector3(p[0], p[1], p[2])));
      const l = new THREE.Line(geo, dashed ? new THREE.LineDashedMaterial({ color: new THREE.Color(css('--ink2')), dashSize: 0.06, gapSize: 0.04 })
                                           : new THREE.LineBasicMaterial({ color: new THREE.Color(css('--ink')) }));
      if (dashed) l.computeLineDistances(); return l;
    };
    trailGroup.add(lineOf(W.pelvis, false), lineOf(W.dpath, true)); world.add(trailGroup);
    // camera framing
    const xs = W.pelvis.map(p => p[0]); const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
    const span = Math.max(2.5, Math.max(...xs) - Math.min(...xs) + 1.5);
    controls.target.set(cx, 0.8, 0); camera.position.set(cx - 0.45 * span, 1.4 + 0.6 * span, 1.45 * span);
    controls.update();
    document.getElementById('t').max = W.M.length - 1; t = 0; applyToggles(); info(); frame();
  }
  function info() {
    const kv = document.getElementById('kv');
    kv.textContent = `${W.group}/${W.family} — new status ${W.status}` + (W.m_clear != null ? `, M clearance ${W.m_clear.toFixed(3)} m` : '') +
      `, runtime ${W.seconds} s` + (W.old_kinds ? `; old scene kinds: ${W.old_kinds.join(', ')}` : '; no old scene');
    const tb = document.getElementById('blocks');
    if (!W.blocks.length) { tb.innerHTML = '<tr><td>No significant counterfactual: the motion is explained by walking.</td></tr>'; return; }
    tb.innerHTML = '<tr><th>counterfactual</th><th>dev m</th><th>old</th><th>new</th></tr>' + W.blocks.map(b =>
      `<tr><td>${b.label}</td><td>${b.dev.toFixed(2)}</td><td>${b.old ?? '–'}</td><td class="${b.new ? 'yes' : 'no'}">${b.new == null ? '–' : (b.new ? 'blocked' : 'passes')}</td></tr>`).join('');
    const lg = document.getElementById('legend');
    lg.innerHTML = W.ghosts.map(g => `<span class="sw" style="background:${g.color}"></span>${g.label}`).join(' &nbsp; ') +
      (W.ghosts.length ? '<br>' : '') + `<span class="sw" style="background:var(--old)"></span>old &nbsp; <span class="sw" style="background:var(--new)"></span>new &nbsp; <span class="sw" style="background:var(--field)"></span>field sources`;
  }
  function frame() {
    pose(bodyGroup.userData.meshes, W.M[t]);
    ghostGroups.forEach(({ group, meshes, gh }) => {
      const f = gh.frames[t];
      group.visible = !!f && document.getElementById('showGhost').checked;
      if (f) pose(meshes, f);
    });
    document.getElementById('t').value = t;
  }
  function applyToggles() {
    oldGroup.visible = document.getElementById('showOld').checked;
    newGroup.visible = document.getElementById('showNew').checked;
    srcGroup.visible = document.getElementById('showSrc').checked;
    trailGroup.visible = document.getElementById('showTrail').checked;
    frame();
  }
  ['showOld', 'showNew', 'showSrc', 'showGhost', 'showTrail'].forEach(id => document.getElementById(id).addEventListener('change', applyToggles));
  const sel = document.getElementById('win');
  DATA.windows.forEach((w, i) => { const o = document.createElement('option'); o.value = i; o.textContent = w.title || w.id; sel.appendChild(o); });
  sel.addEventListener('change', () => load(+sel.value));
  document.getElementById('play').addEventListener('click', e => { playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; });
  document.getElementById('t').addEventListener('input', e => { t = +e.target.value; frame(); });
  function resize() {
    const r = view.getBoundingClientRect(); renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / Math.max(r.height, 1); camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  let last = performance.now();
  function loop(now) {
    const dt = (now - last) / 1000; last = now;
    if (playing && W) { acc += dt * 0.5; while (acc >= W.dt) { acc -= W.dt; t = (t + 1) % W.M.length; frame(); } }
    controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop);
  }
  resize(); load(0); requestAnimationFrame(loop);
})();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--set", required=True)
    ap.add_argument("--windows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--titles", default="", help="window=title|window=title")
    a = ap.parse_args()
    G, _, _ = V.env()
    shapes, kind = shape_table(G)
    R = {json.loads(l)["window"]: json.loads(l) for l in open(a.results)}
    S = {json.loads(l)["window"]: json.loads(l) for l in open(a.set)}
    titles = dict(t.split("=", 1) for t in a.titles.split("|") if "=" in t)
    wins = []
    for wid in a.windows.split(","):
        rec = R[wid]; old = None
        if rec.get("old"):
            best = max(rec["old"], key=lambda o: sum(b["blocked"] for b in (o.get("block") or {}).values()))
            old = V.load_old(best["scene"])
        j = window_json(rec, S[wid], old, kind)
        j["title"] = titles.get(wid, f"{S[wid]['family']}: {wid}")
        wins.append(j)
        print("html window", wid, flush=True)
    data = json.dumps(dict(shapes=shapes, windows=wins), separators=(",", ":")).replace("</", "<\\/")
    Path(a.out).write_text(TEMPLATE.replace("__DATA__", data))
    print("html", a.out, f"{Path(a.out).stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
