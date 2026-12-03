#!/bin/bash
# Natural motion S3 planner training (docs/cos_natural_motion.md): up to 2 trainings share one gpu-partition GPU.
#   CODE=~/cat_worktrees/nat_<sha> RUNS="cos:0 ws:0" sbatch --export=ALL hpc/nat_s3_train.sbatch
# RUNS: ARM:SEED pairs (ARM in cos|nocf|ws). Mix per run = the 12 planner-v1 train shards of the COS C2 / E1 mix + every
# train shard of $S3/data/ARM; held-out = v1 test + ARM test (val takes). From scratch (fresh normalizer, no --init),
# 40k steps, lr 3e-4, warmup 1000, batch 512, EMA, chord goals on COS, history 3 (dropout 0.3), aux losses, COS share 0.5.
# Each run stops cleanly after MAXMIN minutes (resume.pt); resubmit the same RUNS to continue.
#SBATCH --job-name=nat_s3
#SBATCH --output=/l/users/konstantin.smirnov/cos/natural/logs/%x_%j.out
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=40000M
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
export PATH=/usr/local/bin:/usr/bin:/bin
~/bin/lquota_ok || exit 3
set -uo pipefail
L=/l/users/konstantin.smirnov; V1=$L/runs/wbp/planner_v1; CM=$L/cos/c2/planner_cos_v1/mix; S3=$L/cos/natural/s3
export CAT_PATH_MAP=/home/konstantinsmirnov/robotics/Click-and-Traverse-Mjlab=$L/cat_root OMP_NUM_THREADS=4 WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
CC=$HOME/.cache/cosjobs; export XDG_CACHE_HOME=$CC TORCHINDUCTOR_CACHE_DIR=$CC/inductor TRITON_CACHE_DIR=$CC/triton MPLCONFIGDIR=$CC/mpl \
  CUDA_CACHE_PATH=$CC/nv WANDB_DIR=$CC/wandb
cd "${CODE:?}"; P=.venv-mjlab/bin/python
echo "== nat_s3 $(git rev-parse --short HEAD) on $(hostname) $(date -Is) RUNS=${RUNS:?}"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
mix() {   # $1 arm -> $TMPDIR/mix/$1 (symlinks in Slurm's node-local scratch, rebuilt each job; file budget)
  local M=$TMPDIR/mix/$1 A=$S3/data/$1; [[ -f $M/info.json ]] && return
  mkdir -p $M/train $M/test
  for f in $CM/train/v*_state.npy; do k=$(basename $f _state.npy)
    for x in grid state chunk goal meta pose; do ln -sf $(readlink -f $CM/train/${k}_$x.npy) $M/train/${k}_$x.npy; done; done
  for f in $A/train/*_state.npy; do k=$(basename $f _state.npy)
    for x in grid state chunk goal meta pose hist histok; do ln -sf $A/train/${k}_$x.npy $M/train/c${k}_$x.npy; done; done
  for d in $V1/all/test $A/test; do t=$([[ $d == $V1* ]] && echo v || echo c)
    for f in $d/*_state.npy; do k=$(basename $f _state.npy)
      for x in grid state chunk goal meta pose hist histok; do [[ -f $d/${k}_$x.npy ]] && ln -sf $d/${k}_$x.npy $M/test/$t${k}_$x.npy; done; done; done
  $P -c "import json;a=json.load(open('$V1/all/info.json'));b=json.load(open('$A/info.json'));a['scene_types']=list(a['scene_types'])+[None]*(100-len(a['scene_types']))+b['scene_types'];a['schema']='wbp-planner-data-v2-mixed-cos-nat';a['cos']=b;json.dump(a,open('$M/info.json','w'),indent=1)"
  echo "mix $1: v1 $(ls $M/train/v*_state.npy | wc -l) arm $(ls $M/train/c*_state.npy | wc -l) test $(ls $M/test/*_state.npy | wc -l)"
}
for r in $RUNS; do arm=${r%%:*}; seed=${r##*:}; mix $arm; done
for r in $RUNS; do arm=${r%%:*}; seed=${r##*:}; O=$S3/train/${arm}C_s$seed; mkdir -p $O
  ( [[ -f $O/DONE ]] && exit 0
    $P -u scripts/planner_train.py --data $TMPDIR/mix/$arm --out $O --steps ${STEPS:-40000} --device cuda:0 --seed $seed \
      --lr 3e-4 --warmup 1000 --goal-mode chord --hist 3 --hist-dropout 0.3 --cos-share 0.5 \
      --aux ${AUX:-vel0=0.5,deriv=0.2,skate=0.02,self=0.2,clear=0.05} --aux-batch 128 --aux-warmup 5000 \
      --selfcol-calib $L/cos/e5_eval/audit/selfcol_walk_calibration.json --max-minutes ${MAXMIN:-225} >> $O/train.log 2>&1
    grep -q "TRAIN DONE" $O/train.log && touch $O/DONE ) &
done
wait
for r in $RUNS; do arm=${r%%:*}; seed=${r##*:}; O=$S3/train/${arm}C_s$seed; echo "-- $O: $(grep -c EVAL $O/train.log) evals, $(tail -n 1 $O/train.log | cut -c1-200)"; done
echo "== done $(date -Is)"
