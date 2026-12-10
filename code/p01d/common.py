import csv
import hashlib
import json
import os
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(os.environ["BASE_DIR"])
OLD = ROOT / "runs/P01"
RUN = ROOT / "runs/P01d"
REPORT = RUN / "report"
MODELS = ROOT / "models/p01d"
def read(path):
    return [json.loads(line) for line in path.open()]
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)
def table(path, rows):
    import io
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
    save(path, f.getvalue())
def failed(key, progress):
    with (REPORT/"failures.log").open("a") as f:
        f.write(f"{datetime.now().isoformat()} {key} {progress}\n{traceback.format_exc()}\n")
def profile(label,n,seconds,peak,total):
    import fcntl
    p=REPORT/"budget_profile.md"
    with (RUN/"budget.lock").open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        text=p.read_text() if p.exists() else '|队列|实测条数|秒|条/秒|峰值 MiB|预计总秒|\n|---|---:|---:|---:|---:|---:|\n'
        save(p,text+f'|{label}|{n}|{seconds:.2f}|{n/seconds:.3f}|{peak}|{total*seconds/n:.1f}|\n')

def overlapping_raid_test_ids():
    calibration = read(OLD / "splits/RAID-calibration.jsonl")
    held = read(OLD / "splits/RAID-human_test.jsonl")
    key = lambda row: (row["domain"], row["title"])
    cal_keys = {key(row) for row in calibration}
    shared = cal_keys & {key(row) for row in held}
    excluded = {row["qid"] for row in held if key(row) in shared}
    assert len(held) == 999 and len(shared) == len(excluded) == 6
    assert not cal_keys.intersection(key(row) for row in held if row["qid"] not in excluded)
    return excluded

def run_once(marker, action, *args, wait=False):
    """Coordinate the same single-card job when either physical GPU can run it."""
    import fcntl
    with (RUN/'locks'/('stage_'+marker.name)).open('a') as claim:
        try:
            fcntl.flock(claim,fcntl.LOCK_EX if wait else fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if not marker.exists():
            action(*args)
            if not marker.is_file():
                raise RuntimeError(f'Missing completion marker: {marker}')
