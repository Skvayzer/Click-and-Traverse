#!/bin/bash
# Render a --save_plans run: RUN=<out dir> SPEED=0.30 OUT=<clip dir> [TILE=1] [ONLY="ids"] [WORKERS=6]
#   [MONTAGE=<final mp4> TABLE=<table.json> REF_TABLE=... REF_LABEL=... REF_NOTE=... NOTE=...] sbatch --export=ALL hpc/e5v_render.sbatch
#SBATCH --job-name=e5v_render
#SBATCH --output=/l/users/konstantin.smirnov/cos/e5_videos/logs/%x_%j.out
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=12
#SBATCH --mem=48000M
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
export PATH=/usr/local/bin:/usr/bin:/bin MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
source $HOME/blinkmimic_e5v/e5v/e5v_env.sh
cd $E5V_CODE
echo "== render RUN=$RUN OUT=$OUT TILE=${TILE:-0} $(hostname) $(date -Is)"
if [ -z "${SKIP_CLIPS:-}" ]; then
$PY -u tools/e5v_render.py --run "$RUN" --scenes ${SCENES:-/l/users/konstantin.smirnov/cos/splits_v2/test200.jsonl} --xml $XML \
    --out "$OUT" --speed ${SPEED:?} --workers ${WORKERS:-6} ${TILE:+--tile} ${ONLY:+--only $ONLY} 2>&1 | grep -v "^Warp\|^Module" | tail -n 25
fi
if [ -n "${MONTAGE:-}" ]; then
  $PY -u tools/e5v_montage.py --clips "$OUT" --table "${TABLE:?}" --out "$MONTAGE" --speed $SPEED ${REF_TABLE:+--ref-table $REF_TABLE} \
      ${REF_LABEL:+--ref-label "$REF_LABEL"} ${REF_NOTE:+--ref-note "$REF_NOTE"} ${NOTE:+--note "$NOTE"} ${KEEP:+--keep $KEEP} 2>&1 | tail -n 30
  ls -la "$MONTAGE"
fi
echo "== done $(date -Is)"
