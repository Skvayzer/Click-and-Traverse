#!/bin/bash
#SBATCH --job-name=e5v_smoke
#SBATCH --output=/l/users/konstantin.smirnov/cos/e5_videos/logs/%x_%j.out
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=8
#SBATCH --mem=40000M
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
export PATH=/usr/local/bin:/usr/bin:/bin
bash $HOME/blinkmimic_e5v/e5v/e5v_smoke.sh
