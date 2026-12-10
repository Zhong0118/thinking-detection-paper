"""Observe other users' GPU processes on school without creating a CUDA context."""
import argparse
import datetime as dt
import os
import pwd
import re
import subprocess
import time
from pathlib import Path


def other_processes(selected):
    smi = subprocess.check_output(["nvidia-smi"], text=True)
    if "| Processes:" not in smi:
        raise RuntimeError("Missing nvidia-smi process table")
    rows = []
    for line in smi.split("| Processes:", 1)[1].splitlines():
        match = re.match(r"\|\s+(\d+)\s+\S+\s+\S+\s+(\d+)\s+(\S+)\s+", line)
        if match:
            gpu, pid, kind = match.groups()
            if selected and gpu not in selected:
                continue
            try:
                uid = Path(f"/proc/{pid}").stat().st_uid
                name = Path(f"/proc/{pid}/comm").read_text().strip()
            except FileNotFoundError:
                continue
            if uid != os.getuid():
                user = pwd.getpwuid(uid).pw_name
                if kind == "G" and user == "jzx" and name in {"Xorg", "gnome-shell", "firefox"}:
                    continue
                rows.append((gpu, pid, kind, user, name))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", nargs="*", help="Physical GPU indices to check")
    selected = set(parser.parse_args().gpu)
    start = time.monotonic()
    while True:
        processes = other_processes(selected)
        elapsed = time.monotonic() - start
        print(dt.datetime.now().astimezone().isoformat(timespec="seconds"),
              f"{elapsed:.0f}s", processes, flush=True)
        if not processes:
            break
        if elapsed > 7200:
            print("P01 §9.4", flush=True)
            raise SystemExit(9)
        time.sleep(min(30, max(1, 7201 - elapsed)))
