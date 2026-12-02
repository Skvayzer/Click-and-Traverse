#!/bin/bash
# Deploy feature/cos-eval-more-scenes HEAD to the cluster as ~/cat_worktrees/evalmore_<sha> (venv/data linked from an existing clone).
set -euo pipefail
cd ~/robotics/cat-energy-cos
SHA=$(git rev-parse --short=7 HEAD); BR=$(git rev-parse --abbrev-ref HEAD)
mkdir -p /tmp/cat-evalmore; B=/tmp/cat-evalmore/evalmore-$SHA.bundle; git bundle create $B $BR >/dev/null
ssh -o BatchMode=yes mbz-hpc "export PATH=/usr/local/bin:/usr/bin:/bin; set -euo pipefail; A=\$HOME/cat_worktrees/energy_overnight_1bc21af; D=\$HOME/cat_worktrees/evalmore_$SHA; P=\$HOME/cat_worktrees/evalmore-$SHA.bundle; if [ -e \$D ]; then echo \$D; exit 0; fi; cat >| \$P; git clone -q --shared --no-checkout \$A \$D; git -C \$D fetch -q \$P refs/heads/$BR; git -C \$D checkout -q --detach FETCH_HEAD; ln -s \$A/.venv-mjlab \$D/.venv-mjlab; ln -s \$A/data/furniture \$D/data/furniture; ln -s /l/users/konstantin.smirnov/cat_root/data/motion_library \$D/data/motion_library; cp -a \$A/outputs \$D/; echo \$D" < $B
