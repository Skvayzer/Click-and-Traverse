#!/bin/bash
# E1 evaluation matrix (ws-ia slot A, 1 GPU): scripts/cos_planner_eval.py on the 2,000 COS held-out situations
# (planner_data_v1/cos_test, seed 0) for every checkpoint, goal modes ref and chord, test box sets SETS
# (cos = Konstantin's scenes; others = E1 counterpart scenes of the same scene names).
#   CODE=~/e1_wt/<sha> TAG=s0 CKS="v1=... cos=... nocf=... ws=..." SETS="cos nocf ws" MODES="ref chord" sbatch --export=ALL hpc/e1_eval.sbatch
#SBATCH --job-name=e1_eval
#SBATCH --output=/l/users/%u/rss_exp/logs/%x_%j.out
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=12
#SBATCH --mem=54000M
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
export PATH=/usr/local/bin:/usr/bin:/bin
source "$HOME/Click-and-Traverse-Mjlab/hpc/env.sh" || exit 1
set -euo pipefail
L=/l/users/konstantin.smirnov; V1=$L/runs/wbp/planner_v1; E=/l/users/$USER/rss_exp/e1
export CAT_PATH_MAP=/home/konstantinsmirnov/robotics/Click-and-Traverse-Mjlab=$L/cat_root OMP_NUM_THREADS=8
cd "${CODE:?}"; P=.venv-mjlab/bin/python
echo "== e1_eval $(git rev-parse --short HEAD) on $(hostname) $(date -Is) TAG=${TAG:?} SETS=${SETS:-cos nocf ws} MODES=${MODES:-ref chord}"
CK=""; for c in ${CKS:?}; do CK="$CK --checkpoint $c"; done
for mode in ${MODES:-ref chord}; do
  for set in ${SETS:-cos nocf ws}; do
    o=$E/eval/$TAG/${mode}_${set}
    [[ -f $o/summary.json ]] && { echo "skip $o"; continue; }
    extra=""
    if [[ $set == cos ]]; then [[ $mode == ref ]] && extra="--bench-data $V1/all"
    else extra="--scenes-manifest $E/scenes/$set/manifest.json"; fi
    echo "-- $mode $set $(date -Is)"
    $P -u scripts/cos_planner_eval.py --cos-data $L/cos/planner_data_v1 $CK --out $o --device cuda:0 --goal-mode $mode $extra ${EVAL_EXTRA:-} 2>&1 | grep -v "^ *$" | tail -12
  done
done
echo "== done $(date -Is)"
