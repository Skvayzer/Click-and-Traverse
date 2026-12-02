#!/bin/bash
# E1 generic CPU job (ws-ia slot A, no GPU). Code frozen in a worktree:
#   CODE=~/e1_wt/<sha> CMD="python -u scripts/e1_synth.py ..." sbatch --export=ALL hpc/e1_cpu.sbatch
#SBATCH --job-name=e1_cpu
#SBATCH --output=/l/users/%u/rss_exp/logs/%x_%j.out
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=12
#SBATCH --mem=54000M
#SBATCH --time=12:00:00
export PATH=/usr/local/bin:/usr/bin:/bin
source "$HOME/Click-and-Traverse-Mjlab/hpc/env.sh" || exit 1
set -euo pipefail
cd "${CODE:?}"
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CAT_PATH_MAP=/home/konstantinsmirnov/robotics/Click-and-Traverse-Mjlab=/l/users/konstantin.smirnov/cat_root
echo "== $CMD on $(hostname) at $(date -Is), code $(git rev-parse --short HEAD)"
eval "$CMD"
echo "== exit $? at $(date -Is)"
