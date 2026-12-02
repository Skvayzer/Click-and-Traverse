# E5 system-video harness on the cluster (source me). Mirrors the W10 server env (e5_server_env.sh): same BM_* flags as the
# unified tracker's training (bm_env.txt), cluster copies of the unified XML (mesh paths fixed) and the proxy proposal.
export E5V=/l/users/konstantin.smirnov/cos/e5_videos
export E5V_CODE=${E5V_CODE:-$HOME/blinkmimic_e5v}           # ~/blinkmimic worktree, branch e5-videos (rss-e5 patch + save_plans)
export CAT_ROOT=${CAT_ROOT:-$HOME/cat_worktrees/cos_9c1edb0} # cat_mjlab identical to d02d7fe (E5's read-only CAT modules)
export PY=/l/users/konstantin.smirnov/cos/tracker/venv/bin/python
export XML=$E5V/assets/g1_training_cluster.xml
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR=$E5V/tmp XDG_CACHE_HOME=$E5V/cache WARP_CACHE_PATH=$E5V/cache/warp CUDA_CACHE_PATH=$E5V/cache/nv \
       TORCHINDUCTOR_CACHE_DIR=$E5V/cache/inductor TRITON_CACHE_DIR=$E5V/cache/triton MPLCONFIGDIR=$E5V/cache/mpl \
       PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export BM_MOTION_GLOB="*.npz" BM_ANCHOR_OBS=1 BM_ROOT_POS_STD=0.1
export BM_UNIFIED=1 BM_UNIFIED_XML=$XML BM_UNIFIED_PROXY=$E5V/assets/proposal.json
export PYTHONPATH=$E5V_CODE/src
mkdir -p $TMPDIR $XDG_CACHE_HOME $WARP_CACHE_PATH $CUDA_CACHE_PATH $E5V/logs $E5V/out
