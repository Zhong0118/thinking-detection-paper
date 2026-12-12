"""Read-only checks for P01f. No historical program's CLI is executed."""
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
import hashlib,json,sys,platform,os
HERE=Path(__file__).resolve().parent
REF=json.loads((HERE/'reference.json').read_text())
BASE=Path('/data/zhongxu/thinking-detection-paper')
def need(value,detail):
    if not value:
        raise ValueError(str(detail))

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for b in iter(lambda:stream.read(4<<20),b""):
            h.update(b)
    return h.hexdigest()

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def write(path,obj):
    tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(path)

def freeze(path,obj):
    if path.exists():
        need(read(path)==obj,'Frozen inputs, code or environment changed. Inspect and choose a new RID.')
    else:
        write(path,obj)

def source_check(repo):
    for rel,want in REF['source_blobs'].items():
        data=(repo/rel).read_bytes()
        got=hashlib.sha1(b'blob '+str(len(data)).encode()+bytes([0])+data).hexdigest()
        need(got==want,'Source drift: '+rel)
    for name,want in REF['e_code'].items():
        need(sha(repo/'code/p01e'/name)==want,'P01e drift: '+name)

def provenance(repo):
    source_check(repo)
    packages={}
    for name in ('numpy','scipy','scikit-learn','torch','transformers'):
        try: packages[name]=version(name)
        except PackageNotFoundError: packages[name]=None
    return dict(reference_commit=REF['commit'],reference_rid=REF['rid'],
                code_sha256={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in ('.py','.json','.sh')},
                python=platform.python_version(),packages=packages,reps=5000,seed=20261212)

def inputs(base,stage):
    for name,h in REF['inputs'].items():
        if '/P01/splits/' in name:
            use=True
        elif 'S30.jsonl' in name:
            use=stage in ('m4check','mechanism','q','l','s2','summary')
        elif name.endswith(('m1_w3_prompt_stability.csv','m4_question_level.csv')):
            use=stage=='mechanism'
        else:
            use=stage=='joint'
        if name.endswith('m1_w3_prompt_stability.csv') and not (base/name).is_file():
            continue  # F12 reports missing values independently.
        if use:
            need(sha(base/name)==h,'Historical file drift: '+name)

def validate_m4(base):
    import m4_repair as e
    root=base/'runs/P01e_A_v2'/REF['rid']/'private/m4'
    manifest=read(root/'manifest.json')
    lock=e.digest(manifest)
    need(lock==REF['manifest'],'Unexpected E M4 manifest')
    warm,formal=e.splits(base)
    orig=e.original(base,formal)
    for key,v in [('warm',warm),('formal',formal),('raw_source',[orig[k] for k in sorted(orig)])]:
        need(manifest[key]==e.digest(v),'P01/E drift: '+key)
    keys=set()
    exact=norm=total=nscores=0
    for row in formal:
        q=row['qid']
        need(q not in keys and '/' not in q and '..' not in q,'bad question key')
        keys.add(q)
        plan=root/'formal/plan'/(q+'.json')
        body=root/'formal/body'/(q+'.json')
        scores=root/'scores'/(q+'.json')
        for path in (plan,body,scores):
            need(path.is_file() and path.resolve()==path,'Missing E input or linked file')
        plans=e.cached(plan,[lock,'formal','plan',q])
        bodies=e.cached(body,[lock,'formal','body',q,e.hashfile(plan)])
        obs=e.cached(scores,[lock,q,e.hashfile(plan),e.hashfile(body)])
        need(len(plans)==len(bodies)==2 and obs['qid']==q and obs['domain']==row['domain']
             and obs['dataset']==row['dataset'] and not obs['failures'],'M4 private input mismatch')
        for p,b in zip(plans,bodies):
            need(p['qid']==b['qid']==q and e.structured(p['answer']) and p['natural'] and b['natural'],'invalid E plan or body')
            total+=1
            exact+=p['answer']==b['answer']
            norm+=p['answer'].split()==b['answer'].split()
        need(len(obs['scores'])==16,'Incomplete raw score grid')
        nscores+=len(obs['scores'])
        for kind in ('think','plan'):
            for mask in (False,True):
                need(e.effects(obs,kind,mask) is not None,'Missing M4 cell')
    need((len(keys),total,nscores,exact,norm)==(60,120,960,0,0),'E counts changed: check private cache')
    return dict(n_questions=len(keys),n_plans=total,n_bodies=total,exact_copies=exact,
                normalized_copies=norm,n_scores=nscores,manifest=lock)

def fileset(base,rels):
    h=hashlib.sha256()
    for rel in rels:
        paths=sorted((base/rel).glob('*.jsonl'))
        need(paths,'Missing historical jsonl folder: '+rel)
        for p in paths:
            h.update(str(p.relative_to(base)).encode()+bytes([0])+bytes.fromhex(sha(p)))
    return h.hexdigest()

def visible_inputs(base,stage,include,news):
    tags=include if stage=='summary' else [stage]
    z={}
    for t in tags:
        if t=='s2':
            for ds in (('RAID',) if news else ('RAID','HC3')):
                v=fileset(base,[f'runs/P01d/scores/S2/{ds}/{n}' for n in (512,2048)])
                need(v==REF['s2'][ds],'S2 input changed: '+ds)
                z[t+ds]=v
        else:
            z[t]=fileset(base,[f'runs/P01d/scores/base/{t.upper()}/{ds}/P0' for ds in ('RAID','HC3')])
    z['generation']=fileset(base,[f'runs/P01/generations/test/{ds}/{mode}'
                       for ds in (('RAID',) if news else ('RAID','HC3')) for mode in ('OFF','ON100','ON100-B')])
    return z

def model_check(base,tag,run):
    # Verify each large shard once per RID. Subsequent calls also check the stat tuple.
    data=base/'models/p01'
    if tag=='s2':
        names=['dactyl-modernbert-base-finetuned']
        expected={}
    else:
        f=tag.upper()
        rel=f'runs/P01d/audit/contracts/{f}_base.json'
        need(sha(base/rel)==REF['inputs'][rel],'Q/L base contract drift')
        meta=read(base/rel)
        names=meta['model_pair']
        expected={data/k/name:h for k,v in meta['models'].items() for name,h in v.items()}
        fast=base/'third_party/fast-detect-gpt/scripts/fast_detect_gpt.py'
        expected[fast]=meta['fast_implementation']
        for name,h in meta['lapd_implementation'].items():
            matches=[p for p in (base/'third_party/LAPD/method').rglob(name) if sha(p)==h]
            need(len(matches)==1,'LAPD source hash mismatch '+name)
            expected[matches[0]]=h
        import torch,transformers
        need(str(torch.__version__)==meta['torch'] and transformers.__version__==meta['transformers'],'P01d scorer library drift')
    paths=set(expected)
    for name in names:
        d=data/name
        weights={p for p in d.iterdir() if p.suffix in ('.safetensors','.bin')}
        need(weights,'Missing model shards: '+name)
        if tag!='s2':
            need({p for p in weights if p.suffix=='.safetensors'}==
                 {p for p in expected if p.parent==d and p.suffix=='.safetensors'},'Weight set changed')
        paths.update(weights)
        paths.update(p for p in d.iterdir() if p.suffix in ('.json','.jinja','.txt','.model'))
    target=run/'private'/('model_'+tag+'.json')
    prev=read(target) if target.exists() else {}
    cache={}
    for p in sorted(paths):
        stat=p.stat()
        key=str(p)
        sig=[str(p.resolve()),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]
        old=prev.get(key,{})
        value=old['sha'] if old.get('sig')==sig else sha(p)
        if p in expected: need(value==expected[p],'Model or scorer drift: '+p.name)
        cache[key]=dict(sig=sig,sha=value)
    freeze(target,cache)
    return digest(cache)

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument('--repo',required=True,type=Path)
    source_check(a.parse_args().repo)
    print('P01/P01d source blobs and P01e code verified.')
