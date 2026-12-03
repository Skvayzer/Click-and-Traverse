#!/bin/bash
# Deploy feature/cos-natural-motion HEAD to the cluster as ~/cat_worktrees/nat_<sha> (venv/data linked from an existing clone).
# Uses the ControlMaster socket of the natural-motion session if present.
set -euo pipefail
cd ~/robotics/cat-wt-natural
SHA=$(git rev-parse --short=7 HEAD); BR=$(git rev-parse --abbrev-ref HEAD)
mkdir -p /tmp/cat-natural; B=/tmp/cat-natural/nat-$SHA.bundle; git bundle create $B $BR >/dev/null
ssh -o ControlMaster=auto -o ControlPath=/tmp/claude-1004/nat_cm2_%r@%h -o ControlPersist=8h -o BatchMode=yes mbz-hpc "export PATH=/usr/local/bin:/usr/bin:/bin; set -euo pipefail; A=\$HOME/cat_worktrees/energy_overnight_1bc21af; D=\$HOME/cat_worktrees/nat_$SHA; P=\$HOME/cat_worktrees/nat-$SHA.bundle; if [ -e \$D ]; then echo \$D; exit 0; fi; cat >| \$P; git clone -q --shared --no-checkout \$A \$D; git -C \$D fetch -q \$P refs/heads/$BR; git -C \$D checkout -q --detach FETCH_HEAD; ln -s \$A/.venv-mjlab \$D/.venv-mjlab; ln -s \$A/data/furniture \$D/data/furniture; ln -s /l/users/konstantin.smirnov/cat_root/data/motion_library \$D/data/motion_library; cp -a \$A/outputs \$D/; echo \$D" < $B
