"""Download public external sources at fixed revisions to the school data disk."""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

SITES = ('academia', 'cooking', 'history', 'travel', 'workplace', 'worldbuilding')
SE = 'HuggingFaceH4/stack-exchange-preferences'
ARXIV = 'librarian-bots/arxiv-metadata-snapshot'
REVISIONS = {SE: 'c7bda74048748f55749cd663c3d8d1025a841fd9',
             ARXIV: 'c428226b689a0e17db2cd55265133b9eca15d97f'}


def fetch(job):
    url, path, digest = job
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    if not path.exists():
        with requests.get(url, stream=True, timeout=90) as response:
            response.raise_for_status()
            with tmp.open('wb') as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
    source = path if path.exists() else tmp
    h = hashlib.sha256()
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f'Checksum mismatch for {path}')
    if source == tmp:
        tmp.replace(path)
    print(path.relative_to(data), digest, flush=True)


if __name__ == '__main__':
    data = Path(os.environ['BASE_DIR']) / 'data/p01h'
    server = os.environ['HF_ENDPOINT']
    jobs = []
    for repo, revision in REVISIONS.items():
        req = requests.get(f'{server}/api/datasets/{repo}/revision/{revision}?blobs=true', timeout=60)
        req.raise_for_status()
        for item in req.json()['siblings']:
            name = item['rfilename']
            if not name.endswith('.parquet'):
                continue
            if repo == SE and name.split('/')[1] not in {s+'.stackexchange.com' for s in SITES}:
                continue
            # The metadata snapshot is ordered by update date. Read the pre-2022 section.
            if repo == ARXIV and name.split('-')[1] not in ('00004','00005','00006'):
                continue
            path = data / repo.split('/')[1] / name
            jobs.append((f'{server}/datasets/{repo}/resolve/{revision}/{name}', path, item['lfs']['sha256']))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, jobs))
