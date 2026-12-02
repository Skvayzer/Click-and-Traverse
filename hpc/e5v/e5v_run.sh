#!/bin/bash
# One closed-loop run + scoring (W10 loop by default). usage: e5v_run.sh NAME PLANNER_PT TRACKER_CKPT SPEED SEED SCENES_JSONL [extra args]
# env: PARTS (default 1; >1 = scene slices merged by e5_merge.py), LOOP (default = W10 flags). Outputs $E5V/out/NAME/.
set -uo pipefail
source "$(dirname "$0")/e5v_env.sh"
NAME=$1; PP=$2; CK=$3; SPD=$4; SEED=$5; S=$6; shift 6
O=$E5V/out/$NAME; mkdir -p $O; PARTS=${PARTS:-1}
LOOP=${LOOP:---mode planner --rtc 1 --dt 1.0 --guide geodesic --geo_inflate 0.25 --score_batch 8000}
COMMON="--train_xml $XML --cat_root $CAT_ROOT"
cd $E5V_CODE
echo "== $NAME planner=$PP tracker=$CK speed=$SPD seed=$SEED scenes=$S parts=$PARTS loop=[$LOOP] extra=[$*] code=$(git rev-parse --short HEAD) $(hostname) $(date -Is)"
run() { $PY -u tools/e5_closed_loop.py $CK --scenes $S --planner $PP $LOOP --speed $SPD --seed $SEED $COMMON "$@" 2>&1 \
          | grep -v "^Module\|^Warp\|took\|nefc overflow\|Warning" | tail -n 30; }
if [ ! -s $O/per_scene.json ]; then
  if [ "$PARTS" -le 1 ]; then run --out $O "$@"
  else N=$(grep -c . $S); STEP=$(( (N + PARTS - 1) / PARTS )); LIST=""
    for k in $(seq 0 $((PARTS - 1))); do run --out $O/p$k --offset $((k * STEP)) --limit $STEP "$@"; LIST="$LIST $O/p$k"; done
    [ -s $O/p$((PARTS - 1))/per_scene.json ] && $PY tools/e5_merge.py --out $O $LIST | tail -n 1
  fi
fi
[ -s $O/per_scene.json ] && [ ! -s $O/table.json ] && $PY tools/e5_score.py --run $O --scenes $S $COMMON 2>&1 | grep -v "^Module\|^Warp\|took" | tail -n 20
echo "== done $NAME $(date -Is)"
