#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source runtime.sh
set -u -o pipefail
data="$BASE_DIR/data/p01"
mkdir -p "$data"
get_file() {
    local repo=$1 revision=$2 name=$3 expected=$4 sha=$5
    local dest="$data/$name"
    if [[ ! -f "$dest" ]]; then
        local url="$HF_ENDPOINT/datasets/$repo/resolve/$revision/$name?download=true"
        local aria="$P01_ENV/aria2"
        if [[ -x "$aria/usr/bin/aria2c" ]]; then
            LD_LIBRARY_PATH="$aria/usr/lib/x86_64-linux-gnu" "$aria/usr/bin/aria2c" \
                --continue=true --auto-file-renaming=false --file-allocation=none \
                --max-connection-per-server=6 --split=6 --min-split-size=16M \
                --max-tries=5 --retry-wait=3 --connect-timeout=20 --timeout=90 \
                --summary-interval=0 --show-console-readout=false --console-log-level=warn \
                --checksum="sha-256=$sha" --dir="$data" --out="$name.part" "$url"
        else
            curl --fail --location --silent --show-error --retry 5 --connect-timeout 20 \
                --speed-limit 1024 --speed-time 120 --continue-at - "$url" -o "$dest.part"
        fi
        [[ $(stat -c %s "$dest.part") == "$expected" ]]
        mv "$dest.part" "$dest"
    fi
    [[ $(stat -c %s "$dest") == "$expected" ]]
    sha256sum "$dest" > "$dest.sha256"
    [[ $(cut -d ' ' -f 1 "$dest.sha256") == "$sha" ]]
    cat "$dest.sha256"
}
get_file Hello-SimpleAI/HC3 4d0ff18143b5a7e1b1e79beb540c04549d1e59d3 reddit_eli5.jsonl 55448695 448cebaf7fdf27560daf6cc87cc1464be4988cf8110c0ec40c40b21c2c0193db &
hc3_pid=$!
get_file liamdugan/raid 865cac74188466cb0c3b7574a10204007b57a459 train.csv 11779491051 52f04ceebc126064e68fbd22d8b736964065745464f4bfd52e488150b49f84e4 &
raid_pid=$!
status=0
wait "$hc3_pid" || status=1
wait "$raid_pid" || status=1
exit "$status"
