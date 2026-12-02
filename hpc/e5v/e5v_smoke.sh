#!/bin/bash
# Smoke: 4 scenes x 4 s with and without --save_plans; outputs must match exactly (flag off = unchanged behaviour).
source "$(dirname "$0")/e5v_env.sh"
cd $E5V_CODE; S=/l/users/konstantin.smirnov/cos/splits_v2/test200.jsonl
PP=/l/users/artem.voronov/rss_exp/e1/train_lf/cosC_s0/train/planner.pt; CK=/l/users/artem.voronov/rss_exp/e5/tracker/unified_s0/ckpt_007000.pt
A="--mode planner --rtc 1 --dt 1.0 --guide geodesic --geo_inflate 0.25 --score_batch 8000 --speed 0.30 --seed 7 --limit 4 --offset 40 --episode_s 4"
for v in off off2 on; do rm -rf $E5V/out/smoke_$v
  $PY -u tools/e5_closed_loop.py $CK --scenes $S --planner $PP $A --train_xml $XML --cat_root $CAT_ROOT --out $E5V/out/smoke_$v \
    $([ $v = on ] && echo --save_plans) 2>&1 | grep -v "^Module\|^Warp\|took\|nefc overflow\|Warning" | tail -n 8; done
$PY - <<PYEOF
import numpy as np, json
d = "$E5V/out/smoke_"
for x, y in (("off", "off2"), ("off", "on"), ("off2", "on")):
    for f in ("rollouts.npz", "replans.npz"):
        a, b = np.load(d + x + "/" + f), np.load(d + y + "/" + f)
        print(x, y, f, "equal", all(np.array_equal(a[k], b[k]) for k in a.files), "max|diff|",
              {k: float(np.abs(a[k].astype(float) - b[k].astype(float)).max()) for k in a.files if a[k].dtype.kind in "fi" and a[k].shape == b[k].shape})
    print(x, y, "per_scene equal", json.load(open(d + x + "/per_scene.json")) == json.load(open(d + y + "/per_scene.json")))
    sa, sb = json.load(open(d + x + "/summary.json")), json.load(open(d + y + "/summary.json"))
    print(x, y, "summary.args equal", sa["args"] == sb["args"] if y != "on" else {k: v for k, v in sb["args"].items() if k != "save_plans"} == sa["args"])
p = np.load(d + "on/plans.npz"); print({k: (p[k].shape, str(p[k].dtype)) for k in p.files})
PYEOF
