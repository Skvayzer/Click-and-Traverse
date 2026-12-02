#!/bin/bash
# E1 planner training (ws-ia slot A, 1 GPU), the hpc/cos_planner.sbatch recipe: mix = the same 12 planner-v1 train
# shards as the COS C2 mix (its v* symlinks) + all train shards of ARMDATA; held-out = v1 test + ARMDATA test (val takes);
# warm start planner v1, 20k steps, lr 1.5e-4, warmup 500, batch 512, EMA (planner_train.py defaults). No eval here.
#   CODE=~/e1_wt/<sha> ARMDATA=/l/.../e1/data/nocf OUT=/l/.../e1/train/nocf_s0 SEED=0 sbatch --export=ALL hpc/e1_train.sbatch
#SBATCH --job-name=e1_train
#SBATCH --output=/l/users/%u/rss_exp/logs/%x_%j.out
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=12
#SBATCH --mem=54000M
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
export PATH=/usr/local/bin:/usr/bin:/bin
source "$HOME/Click-and-Traverse-Mjlab/hpc/env.sh" || exit 1
set -euo pipefail
L=/l/users/konstantin.smirnov; V1=$L/runs/wbp/planner_v1; CM=$L/cos/c2/planner_cos_v1/mix
export CAT_PATH_MAP=/home/konstantinsmirnov/robotics/Click-and-Traverse-Mjlab=$L/cat_root OMP_NUM_THREADS=8
cd "${CODE:?}"; P=.venv-mjlab/bin/python
echo "== e1_train $(git rev-parse --short HEAD) on $(hostname) $(date -Is) ARMDATA=${ARMDATA:?} OUT=${OUT:?} SEED=${SEED:-0} V1ONLY=${V1ONLY:-} EXTRA=${TRAIN_EXTRA:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
M=$OUT/mix; mkdir -p $M/train $M/test
if [[ ! -f $M/info.json ]]; then
  nv=0
  for f in $CM/train/v*_state.npy; do k=$(basename $f _state.npy); nv=$((nv+1))     # keep C2's link names (v102, v202, ...)
    for x in grid state chunk goal meta pose; do ln -sf $(readlink -f $CM/train/${k}_$x.npy) $M/train/${k}_$x.npy; done; done
  na=0
  [[ -n "${V1ONLY:-}" ]] && ARMDATA=$V1/all     # v1-only control: no arm shards; held-out and info from planner v1
  [[ -n "${V1ONLY:-}" ]] || for f in $ARMDATA/train/*_state.npy; do k=$(basename $f _state.npy); na=$((na+1))
    for x in grid state chunk goal meta pose; do ln -sf $ARMDATA/train/${k}_$x.npy $M/train/c${k}_$x.npy; done; done
  for d in $V1/all/test $([[ -n "${V1ONLY:-}" ]] || echo $ARMDATA/test); do t=$([[ $d == $V1* ]] && echo v || echo c)
    for f in $d/*_state.npy; do k=$(basename $f _state.npy)
      for x in grid state chunk goal meta pose; do ln -sf $d/${k}_$x.npy $M/test/$t${k}_$x.npy; done; done; done
  $P -c "import json;a=json.load(open('$V1/all/info.json'));b=json.load(open('$ARMDATA/info.json'));a['scene_types']=list(a['scene_types'])+[None]*(100-len(a['scene_types']))+b['scene_types'];a['schema']='wbp-planner-data-v2-mixed-cos';a['cos']=b;json.dump(a,open('$M/info.json','w'),indent=1)"
  echo "mixed: v1 shards $nv (as COS C2), arm shards $na, v1 links $(ls $M/train/v*_state.npy | wc -l)"
fi
[[ -f $OUT/train/planner.pt ]] || $P -u scripts/planner_train.py --data $M --out $OUT/train --steps ${STEPS:-20000} --device cuda:0 \
    --init $V1/train/planner.pt --warmup ${WARMUP:-500} --lr ${LR:-1.5e-4} --seed ${SEED:-0} ${TRAIN_EXTRA:-}
echo "== done $(date -Is)"
