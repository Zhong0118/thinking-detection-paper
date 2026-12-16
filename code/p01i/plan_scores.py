"""Pre-tokenize and lock exact scoring jobs before any GPU readout."""
from collections import Counter
from transformers import AutoTokenizer
from base_i import *
from h1 import paths
from text_ops import seed_for
from h1 import VERSION

FOLDERS={'S1':'ai-text-detector-v1.01','S2':'dactyl-modernbert-base-finetuned','D3':'falcon-7b'}
LIMITS={'S1':768,'S2':2048,'D3':512}
def tokens(d):
    if d in EXTRA:
        tok=AutoTokenizer.from_pretrained(B/'models/p01'/FOLDERS[d],local_files_only=True)
        if d=='D3':
            assert tok.vocab==AutoTokenizer.from_pretrained(B/'models/p01/falcon-7b-instruct',local_files_only=True).vocab
            if not tok.pad_token:tok.pad_token=tok.eos_token
        return tok,None
    b,u=[AutoTokenizer.from_pretrained(p,local_files_only=True) for p in paths(d)]
    return u,b

def manifest(f,info,legacy):
    tok,bt=tokens(f)
    extra=f in EXTRA
    contract=dict(family=f,models=digest(info['models'][f]),packages=info['packages'],version='W150-v1',
                  template='P0' if not extra else 'body',cap=LIMITS.get(f),special=extra,
                  dtype='fp32' if f in ('S1','S2') else 'bf16',padding=tok.padding_side,
                  truncation=tok.truncation_side,bos=tok.bos_token_id,pad=tok.pad_token_id,
                  h1=info['old_protocol'],draws=None if extra else 10000)
    fingerprint=digest(contract)
    jobs=[];mapping=[]; groups=Counter()
    for row in lines(P/'documents.jsonl'):
        q,m,run=row['qid'],row['mode'],row['run']
        k=iid(run,q,m)
        seen={}
        for v,t in row['texts'].items():
            if extra and v!='flat_h1':continue
            if v.startswith('source') and (run!='human' and f not in (run[0],'L')):continue
            ids=tok.encode(t,add_special_tokens=extra,verbose=False)
            length=len(ids)
            if extra and length>LIMITS[f]:
                ids=tok.encode(t,truncation=True,max_length=LIMITS[f],verbose=False)
            if not extra:assert len(ids)>1 and ids==bt.encode(t,add_special_tokens=False)
            seed=None if extra else seed_for(VERSION,'lapd',f,run,q,m)
            tok_sha=digest(ids)
            key=digest([fingerprint,k,seed,tok_sha])
            if v=='legacy_h1':
                ref=legacy[k]['reference'][f]
                assert len(ids)==ref['targets']+1 and seed==ref['seed']
                seen[key]='legacy_h1'
            alias=seen.get(key)
            meta=dict(key=k,view=v,token_sha=tok_sha,total=length,actual=len(ids),truncated=int(len(ids)<length),
                      uid=key,seed=seed,alias=alias or '',text_sha=row['hashes'][v],
                      identity=digest([v,row['hashes'][v],row['source_sha'],key]))
            if not alias:
                jobs.append(dict(**meta,run=run,qid=q,mode=m,domain=row['domain'],ids=ids))
                seen[key]=v
            mapping.append(meta)
            groups[v,run,m,'legacy' if alias=='legacy_h1' else 'shared' if alias else 'new']+=1
    # Fixed H1 anchors from both human and AI, identities verified before any new score.
    anchors=[]
    if not extra:
        docs=lines(P/'documents.jsonl')
        for row in docs:
            if row['mode'] in {a['mode'] for a in anchors}:continue
            k=iid(row['run'],row['qid'],row['mode'])
            ref=legacy[k]
            anchors.append(dict(run=row['run'],qid=row['qid'],mode=row['mode'],
                ids=tok.encode(row['texts']['legacy_h1'],add_special_tokens=False),key=k,
                expected={d:a for d,a in ref['scores'].items() if d.endswith('_'+f)}))
            if len(anchors)==4:break
    out=P/f'plan_{f}'
    out.mkdir(exist_ok=True)
    records(out/'map.jsonl',mapping)
    records(out/'jobs.jsonl',jobs)
    put(out/'anchors.json',anchors)
    print(f,len(jobs),len(mapping),'truncated',sum(r['truncated'] for r in mapping))
    return dict(contract=contract,n=len(jobs),anchors=len(anchors),
                sha={p:sha(out/p) for p in ('jobs.jsonl','map.jsonl','anchors.json')}),[
                dict(family=f,view=v,run=r,mode=m,status=s,n=n) for (v,r,m,s),n in groups.items()]
def main():
    log('plan_start')
    info=get(R/'inputs.json')
    inp=get(R/'samples.json')
    for k,h in inp['private_sha'].items():assert sha(P/k)==h
    legacy={r['key']:r for r in lines(P/'legacy.jsonl')}
    plans={}; counts=[]
    for item in csvs(R/'baseline_inventory.csv'):
        f=item['family']
        if item['state']!='AVAILABLE':continue
        try:
            plans[f],rows=manifest(f,info,legacy)
            counts.extend(rows)
        except Exception as e:
            if f not in EXTRA:raise
            log('unavailable',family=f,reason=repr(e))
            print(f,repr(e))
    put(R/'plans.json',plans)
    table(R/'cache_plan.csv',counts)
    log('plan_ok')
if __name__=='__main__':main()
