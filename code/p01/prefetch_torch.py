"""Stage verified compatible PyPI wheels on /data for the generation backend installer."""
import concurrent.futures
import os
from pathlib import Path

import requests
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename

from transfer import checked_download

ROOT=Path(os.environ["BASE_DIR"])
TARGET=ROOT/"pip_cache/wheels-p01"
TAGS=set(sys_tags())


def package(name,version):
    response=requests.get(f"https://pypi.org/pypi/{name}/{version}/json",timeout=40)
    response.raise_for_status()
    meta=response.json()
    chosen=next(f for f in meta["urls"] if f["filename"].endswith(".whl") and
                TAGS.intersection(parse_wheel_filename(f["filename"])[3]))
    return meta,chosen


def fetch(record):
    original=record["url"]
    suffix=original.split("/packages/")[1]
    for url in ["https://mirrors.aliyun.com/pypi/packages/"+suffix,
                "https://pypi.mirrors.ustc.edu.cn/packages/"+suffix,original]:
        try:
            checked_download(url,TARGET/record["filename"],record["size"],record["digests"]["sha256"])
            print("Verified",record["filename"],flush=True)
            return
        except Exception as e:print("Retry",record["filename"],type(e).__name__,flush=True)
    raise RuntimeError(record["filename"])


if __name__=="__main__":
    meta,torch=package("torch","2.8.0")
    needed=[torch]
    for text in meta["info"]["requires_dist"]:
        req=Requirement(text)
        if (req.name.startswith("nvidia-") or req.name=="triton") and (not req.marker or req.marker.evaluate()):
            version=next(s.version for s in req.specifier if s.operator=="==")
            needed.append(package(req.name,version)[1])
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(fetch,needed))
    (TARGET/"verified-torch-2.8.0.txt").write_text("\n".join(f["filename"] for f in needed)+"\n")
