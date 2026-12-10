#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source runtime.sh
while [[ ! -s "$BASE_DIR/data/p01/train.csv.sha256" ]]; do
    sleep 15
done
grep -q '^52f04ceebc126064e68fbd22d8b736964065745464f4bfd52e488150b49f84e4 ' "$BASE_DIR/data/p01/train.csv.sha256"
"$P01_ENV/bin/python" -u prepare_data.py RAID
