"""Post-pilot W100 sensitivity analysis. Separate files, same frozen scoring functions."""
import json
import sys
import time

from common import save
from smol_audit import lines
from h1 import REPORT,WORK,PRIMARY
from h1_score import Scorer,documents
from text_ops import window


def short_docs(run):
    if run=='human':
        for r,text in documents(run):
            yield r,window(text,100)
    else:
        assert json.loads((REPORT/f'{run}_progress.json').read_text())['complete']
        for path in sorted((WORK/run).glob('*.json')):
            for r in json.loads(path.read_text())['outputs']:
                text = window(r['text'],100)
                if r['valid'] and text:
                    yield {k:r[k] for k in ('source','domain','qid','mode')},text


def run_short(family,run):
    assert run in (PRIMARY,'S-natural-1')
    scorer = None
    for src in ('human',run):
        label = src+'-W100'
        status = REPORT/f'{label}_{family}_scoring.json'
        if status.exists() and json.loads(status.read_text())['complete']:
            continue
        if scorer is None:
            scorer = Scorer(family)
        dest = WORK/'scores'/family/label
        dest.mkdir(parents=True,exist_ok=True)
        docs = list(short_docs(src))
        t = time.monotonic()
        for i in range(0,len(docs),160):
            path = dest/f'{i:05d}.jsonl'
            part = docs[i:i+160]
            if path.exists():
                out = list(lines(path))
                assert [(v['qid'],v['mode']) for v in out]==[(r['qid'],r['mode']) for r,text in part]
            else:
                out = scorer.score(label,[(r,scorer.encode(text)) for r,text in part])
                save(path,''.join(json.dumps(r,allow_nan=False)+'\n' for r in out))
            n = i+len(out)
            save(status,json.dumps(dict(done=n,target=len(docs),complete=n==len(docs),
                                        elapsed=time.monotonic()-t),indent=2))
            print(family,label,n,len(docs),flush=True)


if __name__=='__main__':
    run_short(*sys.argv[1:])
