import hashlib
import os
import subprocess
from pathlib import Path


def checked_download(url, target, size, sha):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == size:
        digest = hashlib.sha256()
        with target.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() == sha:
            return
        raise ValueError(f"Unexpected checksum for {target.name}")
    prefix = Path(os.environ["BASE_DIR"]) / "envs/p01/aria2/usr"
    part = target.with_name(target.name + ".part")
    # huggingface_hub's incomplete files are sequential and keyed by the LFS digest.
    if not part.exists():
        old = list((target.parent / ".cache/huggingface/download").glob(f"*.{sha}.incomplete"))
        if len(old) == 1:
            old[0].rename(part)
    env = dict(os.environ, LD_LIBRARY_PATH=str(prefix / "lib/x86_64-linux-gnu"))
    subprocess.run([
        str(prefix / "bin/aria2c"), "--continue=true", "--auto-file-renaming=false",
        "--file-allocation=none", "--max-connection-per-server=6", "--split=6",
        "--min-split-size=16M", "--max-tries=6", "--retry-wait=3", "--timeout=90",
        "--connect-timeout=20", "--show-console-readout=false", "--summary-interval=0",
        "--download-result=hide", "--console-log-level=warn", f"--checksum=sha-256={sha}",
        f"--dir={part.parent}", f"--out={part.name}", url,
    ], check=True, env=env)
    if part.stat().st_size != size or Path(str(part) + ".aria2").exists():
        raise ValueError(f"Incomplete file: {target.name}")
    part.replace(target)
