#!/bin/bash
# Natural motion S3 evaluation (docs/cos_natural_motion.md, S3 pre-registration): scripts/cos_planner_eval.py --natural on
# all COS v3B held-out situations (test takes + val takes pooled: --cos-splits cos_test,test), chord goals, K = 4, every
# S3 planner that finished plus the frozen cosC_s0 / s1 (no history), and the data row.
#   CODE=~/cat_worktrees/nat_<sha> TAG=s3 sbatch --export=ALL hpc/nat_s3_eval.sbatch
# The data's scene index pins the dep-1 scene folders (~/nat_data/natural/v3B/scenes_v3/<source>/scenes.jsonl): they come
# as one tar ($L/cos/natural/v3B/scenes_v3_jsonl.tar), unpacked into Slurm's node-local $TMPDIR and mapped via CAT_PATH_MAP.
#SBATCH --job-name=nat_s3e
#SBATCH --output=/l/users/konstantin.smirnov/cos/natural/logs/%x_%j.out
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=40000M
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
export PATH=/usr/local/bin:/usr/bin:/bin
~/bin/lquota_ok || exit 3
set -uo pipefail
L=/l/users/konstantin.smirnov; S3=$L/cos/natural/s3; FZ=/l/users/artem.voronov/rss_exp/e1/train_lf
tar xf $L/cos/natural/v3B/scenes_v3_jsonl.tar -C $TMPDIR || { echo '== cannot unpack the scene tar'; exit 4; }
export CAT_PATH_MAP="/home/konstantinsmirnov/robotics/Click-and-Traverse-Mjlab=$L/cat_root;/home/konstantinsmirnov/nat_data/natural/v3B/scenes_v3=$TMPDIR/scenes_v3" OMP_NUM_THREADS=8
CC=$HOME/.cache/cosjobs; export XDG_CACHE_HOME=$CC TORCHINDUCTOR_CACHE_DIR=$CC/inductor TRITON_CACHE_DIR=$CC/triton MPLCONFIGDIR=$CC/mpl \
  CUDA_CACHE_PATH=$CC/nv WARP_CACHE_PATH=$CC/warp PYTHONDONTWRITEBYTECODE=1
cd "${CODE:?}"; P=.venv-mjlab/bin/python
echo "== nat_s3e $(git rev-parse --short HEAD) on $(hostname) $(date -Is) TAG=${TAG:=s3}"
CK=""
for a in cos ws nocf; do for s in 0 1; do f=$S3/train/${a}C_s$s/planner.pt
  grep -q "TRAIN DONE" $S3/train/${a}C_s$s/train.log 2>/dev/null && CK="$CK --checkpoint s3_${a}C_s$s=$f"; done; done
for s in 0 1; do CK="$CK --checkpoint frozen_cosC_s$s=$FZ/cosC_s$s/train/planner.pt"; done
echo "checkpoints:$CK"
O=$S3/eval/$TAG; mkdir -p $O
$P -u scripts/cos_planner_eval.py --cos-data $S3/data/cos $CK --out $O --device cuda:0 --goal-mode chord --natural \
   --cos-splits cos_test,test --n-cos 100000 --samples 4 2>&1 | grep -v "^ *$" | tail -40
echo "== done $(date -Is)"
