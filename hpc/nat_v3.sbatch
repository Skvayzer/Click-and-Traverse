#!/bin/bash
# COS v3 (docs/cos_natural_motion.md, S2): mine (levelled) -> synth new high_step/crawl windows -> C0 -> audit gates -> open walks
# -> build. CPU only.   CODE=~/cat_worktrees/nat_<sha> sbatch --export=ALL hpc/nat_v3.sbatch
#SBATCH --job-name=nat_v3
#SBATCH --output=/l/users/konstantin.smirnov/cos/natural/logs/%x_%j.out
#SBATCH --partition=gpu
#SBATCH --exclude=gpu-01
#SBATCH --cpus-per-task=32
#SBATCH --mem=40000M
#SBATCH --time=16:00:00
export PATH=/usr/local/bin:/usr/bin:/bin
set -euo pipefail
cd "${CODE:?}"; P=.venv-mjlab/bin/python
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CAT_PATH_MAP=/home/konstantinsmirnov/robotics/Click-and-Traverse-Mjlab=/l/users/konstantin.smirnov/cat_root
L=/l/users/konstantin.smirnov/cos; O=$L/natural/v3; mkdir -p $O; J=${JOBS:-30}
echo "== nat_v3 $(git rev-parse --short HEAD) $(hostname) $(date -Is)"
[ -s $O/windows_new.jsonl ] || $P -u scripts/cos_v3.py mine --manifest $L/scenes_v2/manifest.json --out $O --jobs $J
[ -s $O/new/manifest.json ] || $P -u scripts/cos_v3.py synth --out $O --gait-bank $L/gait_bank_v1.pkl --jobs $J
[ -s $O/new_c0/manifest.json ] || $P -u scripts/cos_clean.py --manifest $O/new/manifest.json --out $O/new_c0 --jobs $J
[ -s $O/audit.jsonl ] || $P -u scripts/cos_v3.py audit --manifest $L/scenes_v2/manifest.json --new $O/new_c0/manifest.json --out $O --jobs $J
[ -s $O/walks/scenes.jsonl ] || $P -u scripts/cos_v3.py walks --manifest $L/scenes_v2/manifest.json --out $O --jobs $J
$P -u scripts/cos_v3.py build --out $O
echo "== done $(date -Is)"
