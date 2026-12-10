import os
from pathlib import Path
from urllib.parse import urlencode

import requests

from transfer import checked_download


REVISIONS = {
    "Meta-Llama-3-8B": "3c106cb086f5e199463f5ff08a1c3ebf2e7bc8dd",
    "Meta-Llama-3-8B-Instruct": "e9f7e7d3fa08b550ea228e38bb5501d35be92c0d",
}


if __name__ == "__main__":
    root = Path(os.environ["BASE_DIR"])
    for name, revision in REVISIONS.items():
        repo = "LLM-Research/" + name
        api = "https://www.modelscope.cn/api/v1/models/" + repo
        response = requests.get(api + "/repo/files", params={"Revision": revision, "Recursive": "true"}, timeout=30)
        response.raise_for_status()
        files = response.json()["Data"]["Files"]
        for entry in files:
            path = entry["Path"]
            if (entry["Type"] == "blob" and "/" not in path
                    and (path.endswith((".json", ".safetensors")) or path in {"LICENSE", "README.md", "USE_POLICY.md"})):
                url = api + "/repo?" + urlencode({"Revision": revision, "FilePath": path})
                checked_download(url, root / "models/p01" / name / path, entry["Size"], entry["Sha256"])
                print("Verified", name, path, flush=True)
        out = root / "runs/P01/revisions"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.txt").write_text(f"{repo} {revision} ModelScope\n")
