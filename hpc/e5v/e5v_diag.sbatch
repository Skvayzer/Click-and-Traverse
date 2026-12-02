#!/bin/bash
# Planner-vs-tracker diagnostic video + metrics: PRUN=<planner run> ORUN=<oracle run> OUT=<dir> [NOVIDEO=1] sbatch --export=ALL hpc/e5v_diag.sbatch
#SBATCH --job-name=e5v_diag
#SBATCH --output=/l/users/konstantin.smirnov/cos/e5_videos/logs/%x_%j.out
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=10
#SBATCH --mem=40000M
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
export PATH=/usr/local/bin:/usr/bin:/bin MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
source $HOME/blinkmimic_e5v/e5v/e5v_env.sh
cd $E5V_CODE
$PY -u tools/e5v_diag.py --planner-run "$PRUN" --oracle-run "$ORUN" --scenes ${SCENES:-/l/users/konstantin.smirnov/cos/splits_v2/test200.jsonl} \
    --xml $XML --out "$OUT" --workers ${WORKERS:-4} ${NOVIDEO:+--no-video} 2>&1 | grep -v "^Warp\|^Module" | tail -n 60
echo "== done $(date -Is)"
