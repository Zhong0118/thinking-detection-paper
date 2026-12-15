"""Frozen primary H1 inputs and common identifiers. No detector values are read here."""
import csv
import json
import os
from itertools import zip_longest
from pathlib import Path

from common import ROOT, read, save, sha
from generate import PARAMS
from smol_audit import digest
from text_ops import seed_for

H = Path(os.environ['H'])
RUN = H/'H1'
WORK, REPORT = RUN/'private', RUN/'report'
SOURCES = ('SE','arXiv')
MODES = ('OFF','ON100')
MODELS = {'Q':('Qwen3-8B-Base','Qwen3-8B'), 'L':('Meta-Llama-3-8B','Meta-Llama-3-8B-Instruct'),
          'S':('SmolLM3-3B-Base','SmolLM3-3B')}
VERSION = 'H1-20261212-v1'
LIMIT = 8192
CONTEXT = 12288
PRIMARY = 'Q-natural-1'
# The first independent pair is the primary sample. No replacing short or unparsed answers.
RUNS = (PRIMARY,'S-natural-1','Q-natural-2','Q-bridge-1','S-natural-2','S-bridge-1')


def paths(family):
    folder = ROOT/'models'/('p01d' if family=='S' else 'p01')
    return [folder/k for k in MODELS[family]]


def lock(path,data):
    raw = json.dumps(data,sort_keys=True,ensure_ascii=False,indent=2)+'\n'
    if path.exists():
        if path.read_text()!=raw:
            raise RuntimeError('Frozen file differs: '+path.name)
    else:
        save(path,raw)


def tasks():
    lists = [read(H/'private'/f'{source}_tasks.jsonl') for source in SOURCES]
    return [r for group in zip_longest(*lists) for r in group if r]


def seed(run,qid,mode):
    return seed_for(VERSION,run,qid,mode)


def file_rows(name):
    with (H/'report'/name).open() as f:
        return list(csv.DictReader(f))


def verify():
    files = {r['file']:r['sha256'] for r in file_rows('external_manifest.csv')}
    files.update({r['source']+'_tasks.jsonl':r['tasks_sha256'] for r in file_rows('prompt_tokens.csv')})
    for name,h in files.items():
        if sha(H/'private'/name)!=h:
            raise ValueError(name+' changed')
    return files


def freeze():
    files = verify()
    rows = tasks()
    assert len(set(r['qid'] for r in rows)) == len(rows)
    weights = {}
    for family in MODELS:
        for folder in paths(family):
            print('fingerprint',folder.name,flush=True)
            weights[folder.name] = {p.name:digest(p) for p in sorted(folder.iterdir())
                                    if p.suffix in ('.json','.txt','.jinja','.safetensors','.model')}
            assert any(k.endswith('.safetensors') for k in weights[folder.name])
    lock(REPORT/'protocol.json',dict(version=VERSION,inputs=files,models=weights,
          primary=PRIMARY,gen_runs=RUNS,params=PARAMS,limit=LIMIT,max_context=CONTEXT,
          seeds='seed_for(version, run, qid, mode)',modes=MODES,
          order='alternate sources SE/arXiv in frozen task order, then remainder',
          prompts={s:sum(r['source']==s for r in rows) for s in SOURCES},
          endpoint='mean across sources of (ON-OFF LAPD_Q) - (ON-OFF LAPD_L); Q-natural-1; paired natural parseable W150',
          calibration='per source x detector linear quantile .99, strict >; same threshold for all generations',
          lapd='published 10000 draws; analytic counterpart separate',bootstrap='5000 stratified pairs and humans with refit',
          secondary=['same-forward 2x2 moments','Fast','0.5/2/5%','AUROC','mean TPR 0-1%',
                     'paired coverage','all requests','within-mode variability','bridge','cross-generator']))
    print('protocol',sha(REPORT/'protocol.json'),flush=True)


if __name__=='__main__':
    freeze()
