"""Verify the M2 human-score inputs before using them for the M3 matrix."""
import hashlib
import inspect
import json
from pathlib import Path
from common import OLD, ROOT, RUN, REPORT, save, sha

def weight_digest(path):
    stat=path.stat()
    signature=[str(path.resolve()),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]
    cache=RUN/'audit/weights'/path.parent.name/(path.name+'.json')
    if cache.exists():
        previous=json.loads(cache.read_text())
        if previous['signature']==signature:return previous['sha256']
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    after=path.stat()
    assert (stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns)
    save(cache,json.dumps(dict(signature=signature,sha256=h.hexdigest())))
    return h.hexdigest()

def contract(f):
    from m2_templates import FAMILIES, Pair, logits, render_prefix, seed_for, clean, window, get_sampling_discrepancy, token_level_sample_ll_mul
    from transformers import AutoTokenizer
    import torch,transformers
    models={}
    for name in FAMILIES[f]:
        folder=ROOT/'models/p01'/name
        shards=sorted(folder.glob('*.safetensors'))
        assert shards
        models[name]={p.name:weight_digest(p) for p in shards}
        for p in sorted(folder.glob('*.json')):models[name][p.name]=sha(p)
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    contexts=['P0','P1a']+(['P1b'] if f=='Q' else [])
    source=lambda fn:hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
    return dict(model_pair=list(FAMILIES[f]),models=models,torch=str(torch.__version__),transformers=transformers.__version__,
                shared_context_ids={k:render_prefix(f,tok,k,'Write a helpful response.') for k in contexts},
                methods={fn.__name__:source(fn) for fn in (render_prefix,Pair.forward,Pair.stats,logits,window,clean,seed_for)},
                lapd_implementation={p.name:sha(p) for p in {Path(inspect.getfile(get_sampling_discrepancy)),Path(inspect.getfile(token_level_sample_ll_mul))}},
                fast_implementation=sha(ROOT/'third_party/fast-detect-gpt/scripts/fast_detect_gpt.py'),
                frozen_human_splits={f'{ds}/{c}':sha(OLD/f'splits/{ds}-{c}.jsonl') for ds in ('RAID','HC3') for c in ('human_test','calibration')},
                window='clean W150',answer_mask='answer token 2 through end',dtype='BF16 forward, FP32 logits',
                statistic='paired LAPD and analytic Fast-DetectGPT',shared_prefix='both models',seed='p01d-paired/dataset/qid/condition/W150')

def check(f,scope):
    spec=contract(f)
    path=RUN/f'audit/contracts/{f}_{scope}.json'
    if path.exists():
        assert json.loads(path.read_text())==spec,(f,scope,'incompatible score cache')
    else:
        assert not any((RUN/f'scores/{scope}/{f}').rglob('*.jsonl')),(f,scope,'unversioned score cache')
        save(path,json.dumps(spec,sort_keys=True))
    return path

def verify_reuse():
    rows=[]
    for f in ('Q','L'):
        base=check(f,'base')
        gen=check(f,'smolgen')
        assert sha(base)==sha(gen),(f,'M2/M3 score protocol mismatch')
        rows.append(dict(family=f,shared_contexts=list(json.loads(base.read_text())['shared_context_ids']),
                         m2_contract_sha256=sha(base),m3_contract_sha256=sha(gen)))
    save(REPORT/'m2_m3_cache_audit.json',json.dumps(rows,indent=2))

if __name__=='__main__':
    import sys
    for f in ('Q','L'):
        if sys.argv[1]=='prepare':
            spec=contract(f)
            print(f,len(spec['models']),'models fingerprinted',flush=True)
        else:raise ValueError(sys.argv[1])
