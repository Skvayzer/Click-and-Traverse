#!/bin/bash
# Closed-loop runs (one or more, sequential): RUNS="NAME|PLANNER|TRACKER|SPEED|SEED|SCENES|extra args;..." sbatch --export=ALL hpc/e5v_loop.sbatch
#SBATCH --job-name=e5v_loop
#SBATCH --output=/l/users/konstantin.smirnov/cos/e5_videos/logs/%x_%j.out
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=12
#SBATCH --mem=54000M
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
export PATH=/usr/local/bin:/usr/bin:/bin
H=${E5V_HPC:-$HOME/blinkmimic_e5v/e5v}
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
IFS=';' read -ra R <<< "${RUNS:?}"
for r in "${R[@]}"; do IFS='|' read -r n p c v s sc x <<< "$r"; bash $H/e5v_run.sh "$n" "$p" "$c" "$v" "$s" "$sc" $x; done
echo "== e5v_loop done $(date -Is)"
