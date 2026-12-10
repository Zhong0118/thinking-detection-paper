"""Download the pinned public P01 weights to school, one repository at a time."""
import argparse
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, hf_hub_url, snapshot_download

from transfer import checked_download


REVISIONS = {
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-8B-Base": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
    "tiiuae/falcon-7b": "ec89142b67d748a1865ea4451372db8313ada0d8",
    "tiiuae/falcon-7b-instruct": "8782b5c5d8c9290412416618f36a133653e85285",
    "desklib/ai-text-detector-v1.01": "5fdea974cd4287c61674951ec78803aa274e2fb7",
    "ShantanuT01/dactyl-modernbert-base-finetuned": "7421a83052fd234bff0405ce413792fd33e1c2bc",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repos", choices=REVISIONS, nargs="+")
    args = parser.parse_args()
    root = Path(os.environ["BASE_DIR"])
    assert os.environ["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert not os.environ.get("HF_TOKEN")
    for repo in args.repos:
        name = repo.split("/")[-1]
        destination = root / "models/p01" / name
        revision = REVISIONS[repo]
        print("Downloading", repo, REVISIONS[repo], flush=True)
        snapshot_download(
            repo, revision=revision, token=False, local_dir=destination,
            allow_patterns=["*.json", "*.txt", "*.model", "README.md", "configuration_falcon.py", "modeling_falcon.py"],
            ignore_patterns=["*/*", "pytorch_model*"],
            max_workers=3,
        )
        info = HfApi(token=False).model_info(repo, revision=revision, files_metadata=True)
        weights = [s for s in info.siblings if "/" not in s.rfilename and s.rfilename.endswith(".safetensors")]
        if not weights or info.sha != revision:
            raise ValueError(f"Unexpected repository manifest: {repo}")

        def download(s):
            checked_download(hf_hub_url(repo, s.rfilename, revision=revision),
                             destination / s.rfilename, s.size, s.lfs.sha256)
            print("Verified", name, s.rfilename, flush=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(download, weights))
        revisions = root / "runs/P01/revisions"
        revisions.mkdir(parents=True, exist_ok=True)
        (revisions / f"{name}.txt").write_text(f"{repo} {REVISIONS[repo]} hf-mirror\n")
        print("Complete", repo, flush=True)


if __name__ == "__main__":
    main()
