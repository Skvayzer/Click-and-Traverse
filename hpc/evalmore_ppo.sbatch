#!/bin/bash
# eval-more-scenes (docs/cos_eval_more_scenes.md): PPO arm on a benchmark set in mjlab with identical starts (--start-replay) and
# the per-episode qpos export for the shared scorer. CK=<checkpoint> MODE=none|reactive|plan SET=384|E4|tb|proc|cosbal|t200
# OUT=<dir> [PLANNER=<planner.pt> for MODE=plan] [SPEEDS="0.15 0.3"] [SCENES=@file to restrict] (code: CLONE)
#SBATCH --job-name=em_ppo
#SBATCH --output=/l/users/%u/cos/e5_eval/logs/%x_%j.out
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000M
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
export PATH=/usr/local/bin:/usr/bin:/bin
source "$HOME/Click-and-Traverse-Mjlab/hpc/env.sh" || exit 1
set -euo pipefail
L=/l/users/konstantin.smirnov; FP=$L/fullpath; C4=$L/cos/c4; EM=$L/cos/e5_eval/mj
export WANDB_MODE=disabled MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CAT_PATH_MAP=/home/konstantinsmirnov/robotics/Click-and-Traverse-Mjlab=$L/cat_root
cd "${CLONE:?}"; P=.venv-mjlab/bin/python
SPEEDS=${SPEEDS:-0.15 0.3}; NSP=$(echo $SPEEDS | wc -w)
echo "== evalmore_ppo $(git rev-parse --short HEAD) $(hostname) CK=$CK MODE=$MODE SET=$SET PLANNER=${PLANNER:-v1} SPEEDS=$SPEEDS $(date -Is)"
case "$SET" in
  384) S=$FP/eval384; IDS=${SCENES:-@$FP/scenes384.txt}; B=(--bank data/furniture/tablegap_v1 --goal-seed-cache data/furniture/tablegap_v1_goal_column --max-steps 21000) ;;
  E4) E4=$HOME/cat_worktrees/energy_overnight_38b62ce/inputs/planning_v1; S=$FP/evalE4; IDS=${SCENES:-@${E4}_packed/scene_ids.txt}
      B=(--bank $E4 --goal-seed-cache ${E4}_goal --planning-benchmark --max-steps 14500) ;;
  t200) S=$C4/starts; IDS=${SCENES:-@$C4/bank_test_packed/scene_ids.txt}; B=(--bank $C4/bank_test --goal-seed-cache $C4/bank_test_goal --max-steps 4000) ;;
  *) S=$EM/$SET/starts; IDS=${SCENES:-@$EM/$SET/bank_packed/scene_ids.txt}; B=(--bank $EM/$SET/bank --goal-seed-cache $EM/$SET/bank_goal --max-steps ${MAXSTEPS:-15000}) ;;
esac
n=$(grep -c . ${IDS#@})
case "$MODE" in
  plan) M=(--tracker-mix plan=1 --planner-checkpoint ${PLANNER:-$L/runs/wbp/planner_v1/train/planner.pt}) ;;
  none) M=(--tracker-mix none=1) ;;
  reactive) M=() ;;
esac
mkdir -p "$OUT"
$P -u scripts/eval_per_scene.py "$CK" --nominal --subset-fields --episodes 2 --operator-speeds $SPEEDS --num-envs $((n*2*NSP)) \
  --start-replay $S --traversal-metrics --scenes $IDS "${B[@]}" "${M[@]}" --export-qpos --out-dir "$OUT" 2>&1 | tee "$OUT/evaluation.log" | grep -v "^step "
echo "== done $(date -Is)"
