#!/bin/bash
# eval-more-scenes (docs/cos_eval_more_scenes.md): one new evaluation set as an mjlab harness bank + fixed starts + explicit
# E5 rows. KIND=proc|tb|cosbal SET=<name> SPECS=<jsonl> [SPEC_DIR=<tb scene.json dir>] [PLANS=<dir> for cosbal]
# CLONE=~/cat_worktrees/evalmore_<sha> sbatch --export=ALL hpc/evalmore_bank.sbatch
#SBATCH --job-name=em_bank
#SBATCH --output=/l/users/%u/cos/e5_eval/logs/%x_%j.out
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=12
#SBATCH --mem=40000M
#SBATCH --time=8:00:00
export PATH=/usr/local/bin:/usr/bin:/bin
source "$HOME/Click-and-Traverse-Mjlab/hpc/env.sh" || exit 1
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 WANDB_MODE=disabled JAX_PLATFORMS=cpu
L=/l/users/konstantin.smirnov
export CAT_PATH_MAP=/home/konstantinsmirnov/robotics/Click-and-Traverse-Mjlab=$L/cat_root
cd "${CLONE:?}"
B=data/furniture/tablegap_v1; P=.venv-mjlab/bin/python; O=$L/cos/e5_eval/mj/${SET:?}/bank
echo "== evalmore_bank $(git rev-parse --short HEAD) KIND=$KIND SET=$SET SPECS=$SPECS on $(hostname) $(date -Is)"
[[ -f ${O}_packed/manifest.json ]] || "$P" -u scripts/evalmore_bank.py build --kind "${KIND:?}" --specs "${SPECS:?}" \
    ${SPEC_DIR:+--spec-dir $SPEC_DIR} ${PLANS:+--plans $PLANS} --base-manifest "${B}_packed/manifest.json" \
    --output "${O}_packed" --starts "$L/cos/e5_eval/mj/$SET/starts" --workers 12
[[ -f ${O}_collision/manifest.json ]] || "$P" -u -c 'import cat_mjlab, runpy; runpy.run_path("scripts/build_body_collision_bank.py", run_name="__main__")' \
    --field-manifest "${O}_packed/manifest.json" --output "${O}_collision" --base-collision-manifest "${B}_collision/manifest.json" --workers 10
[[ -f ${O}_resets/manifest.json ]] || "$P" -u scripts/build_body_collision_resets.py --cpu-native --field-manifest "${O}_packed/manifest.json" \
    --collision-bank "${O}_collision/manifest.json" --output "${O}_resets"
[[ -f ${O}_goal/cache.json ]] || "$P" -u scripts/build_goal_seed_cache.py --bank "$O" --out "${O}_goal" --scenes "${O}_packed/scene_ids.txt" --workers 10
# explicit E5 rows from the same bank geometry and the same start files
"$P" -u $HOME/blinkmimic_eval/e5eval/build_rows.py --packed "${O}_packed" --collision "${O}_collision" \
    --ids "${O}_packed/scene_ids.txt" --starts "$L/cos/e5_eval/mj/$SET/starts" --set "$SET" \
    --out "$L/cos/e5_eval/sets/$SET.jsonl" ${COS_SPECS:+--cos-specs $COS_SPECS}
echo "== done $(date -Is)"
