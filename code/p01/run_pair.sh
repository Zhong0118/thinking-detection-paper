#!/usr/bin/env bash
# Run one frozen priority group after both dataset warm-ups and detector smoke checks.
set -e
cd "$(dirname "$0")"
source runtime.sh
set -u -o pipefail
test -s "$RUN/warm-pass.json"
test ! -e "$RUN/warm-stop.json"
for c in D1 D2 D3 D4 S1 S2; do
    [[ -s "$RUN/smoke/$c.json" || -s "$RUN/smoke/$c-skipped.txt" ]]
done
methods=0
if [[ -s "$RUN/smoke/D1.json" || -s "$RUN/smoke/D2.json" ]]; then methods=1; fi
for c in D3 D4; do if [[ -s "$RUN/smoke/$c.json" ]]; then methods=$((methods+1)); fi; done
[[ $methods -ge 2 && -s "$RUN/smoke/S1.json" && -s "$RUN/smoke/S2.json" ]] || exit 9
case "$1" in
    primary) conditions=(OFF ON100);;
    resample) conditions=(ON100-B);;
    dose) conditions=(ON50 ON25);;
    *) exit 2;;
esac
bash run_stage.sh RAID test 0 "${conditions[@]}" &
a=$!
bash run_stage.sh HC3 test 1 "${conditions[@]}" &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
exit "$status"
