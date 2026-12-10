#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source runtime.sh
while [[ ! -s "$RUN/revisions/Meta-Llama-3-8B-Instruct.txt" ]]; do sleep 10; done
bash smoke_pair.sh D1 D4
"$P01_ENV/bin/python" - <<'PY'
from generate import RUN
import json
for d in ("D1","D2","D3","D4","S1","S2"):
    with (RUN/f"smoke/{d}.json").open() as f:
        s=json.load(f)
    if s["n"]!=400 or s["auroc"]<.5:
        raise SystemExit(f"Review smoke results for {d}")
PY
bash run_stage.sh RAID warm 0 OFF ON100
exec bash formal.sh RAID 0
