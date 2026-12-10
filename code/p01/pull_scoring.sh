#!/usr/bin/env bash
# Run on the Mac. Copy each completed checkpoint and verify its server manifest.
set -euo pipefail
cd "$(dirname "$0")/../.."
remote=/data/zhongxu/thinking-detection-paper/runs/P01
dest=runs/P01_probe
mkdir -p "$dest"
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=20 -o ControlPath=/tmp/p01s-%C)
export RSYNC_RSH="ssh ${ssh_opts[*]}"
for stage in 1 6; do
    until ssh "${ssh_opts[@]}" school "test -s '$remote/scoring-stage-$stage.done'"; do sleep 20; done
    until ssh "${ssh_opts[@]}" school "cd ~/projects/thinking-detection-paper/code/p01 && source runtime.sh && \"\$P01_ENV/bin/python\" verify_scoring.py $stage && cd '$remote/report' && find . -type f -print0 | sort -z | xargs -0 sha256sum > '$remote/stage-$stage.sha256'" &&
          rsync -a "school:$remote/report/" "$dest/" &&
          ssh "${ssh_opts[@]}" school "cat '$remote/stage-$stage.sha256'" | (cd "$dest" && shasum -a 256 -c -) &&
          ssh "${ssh_opts[@]}" school "date -Is > '$remote/stage-$stage-mac-verified'"; do sleep 60; done
done
