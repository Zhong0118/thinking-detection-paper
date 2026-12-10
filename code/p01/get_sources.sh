#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source runtime.sh
set -u -o pipefail
third_party="$BASE_DIR/third_party"
mkdir -p "$third_party" "$RUN/revisions"
export GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1
for repo in ShantanuT01/DACTYL baoguangsheng/fast-detect-gpt ahans30/Binoculars creator-xi/LAPD; do
    target="$third_party/${repo##*/}"
    if [[ ! -d "$target/.git" ]]; then
        git -c http.proxy= -c http.https://github.com.proxy= clone --depth 1 "https://github.com/$repo.git" "$target"
    fi
    git -C "$target" rev-parse HEAD > "$RUN/revisions/${repo##*/}-source.txt"
done
