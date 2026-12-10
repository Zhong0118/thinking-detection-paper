"""Fetch pinned public data on school after sourcing env.sh. One throttled transfer at a time."""
import argparse
import fnmatch
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path("/data/zhongxu/thinking-detection-paper/b_data")
RELEASES = {
    "LLMTrace": ("iitolstykh/LLMTrace_detection", "332053804f8798177ff2ecb1148e1839ed429ba3"),
    "DAMASHA": ("saiteja33/DAMASHA", "17061412e00ff91dd86ef2f05efe82b08ac3d669"),
    "OpAI": ("OpAI-Bench1/OpAI-Bench", "072c03c7051409346aaba05168d183cf6d863ee9"),
}


def digests(path):
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            sha.update(block)
            git.update(block)
    return sha.hexdigest(), git.hexdigest()


def fetch(dataset, patterns):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.nice(0) < 10:
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES='' and nice -n 10")
    endpoint = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    repo, rev = RELEASES[dataset]
    dest = ROOT / dataset / rev
    dest.mkdir(parents=True, exist_ok=True)
    curl = ["curl", "-q", "-fsSL", "--connect-timeout", "12", "--retry", "2",
            "--speed-time", "45", "--speed-limit", "1024", "--limit-rate", "6M"]
    info = json.loads(subprocess.check_output(curl + [f"{endpoint}/api/datasets/{repo}/revision/{rev}?blobs=true"]))
    if info["sha"] != rev:
        raise ValueError(f"Unexpected revision for {repo}")
    files = [x for x in info["siblings"] if x["rfilename"] == "README.md"
             or any(fnmatch.fnmatchcase(x["rfilename"], pat) for pat in patterns)]
    if len(files) < 2:
        raise ValueError(f"No data for {patterns}")
    for x in sorted(files, key=lambda x: (x["rfilename"] != "README.md", x["rfilename"])):
        name = x["rfilename"]
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        url = f"{endpoint}/datasets/{repo}/resolve/{rev}/{quote(name)}"
        if not path.exists():
            print("fetch", dataset, name, x["size"], flush=True)
            subprocess.run(curl + ["-C", "-", "-o", str(partial), f"{url}?download=true&p02={time.time_ns()}"], check=True)
        check = path if path.exists() else partial
        sha, blob = digests(check)
        if check.stat().st_size != x["size"] or (sha != x["lfs"]["sha256"] if x.get("lfs") else blob != x["blobId"]):
            raise ValueError(f"Checksum mismatch: {name}")
        if check == partial:
            partial.rename(path)
        print("verified", name, sha, flush=True)
        # One sidecar per file so independently resumed batches preserve each other's evidence.
        path.with_name(path.name + ".sha256").write_text(sha + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=RELEASES)
    p.add_argument("patterns", nargs="+")
    args = p.parse_args()
    fetch(args.dataset, args.patterns)

