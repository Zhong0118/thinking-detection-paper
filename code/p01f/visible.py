"""P01f F9, F11. Frozen bodies only. Per-output caches are private."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np

DS = ("RAID", "HC3")
RID = "A2_20261211T165300Z"
WINS = {"W150": 150, "W300": 300, "full": None}
HUM = ("calibration","human_test")
GEN = ("OFF","ON100","ON100-B")
BODY = GEN + ("PLAN-A","PLAN-B")
FAMILIES = {"q": ("lapd_Q","fast_Q"), "l": ("lapd_L","fast_L"), "s2": ("S2",)}

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def enc(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)

def digest(obj):
    return hashlib.sha256(enc(obj).encode()).hexdigest()

def put(path, txt):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(txt,encoding="utf8")
    tmp.replace(path)

def csvout(path, rows):
    check(rows, "missing rows")
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for z in rows for k in z)))
    writer.writeheader()
    writer.writerows(rows)
    put(path,stream.getvalue())

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def lines(p):
    for s in p.open(encoding="utf8"):
        yield json.loads(s)

def byid(rows):
    out={}
    for r in rows:
        check(r['qid'] not in out,'duplicate qid')
        out[r['qid']]=r
    return out

def get_m4(base):
    # Reuse E's existing private source. No call to any generation, fingerprint or writer.
    import m4_repair as E
    work=base/f"runs/P01e_A_v2/{RID}/private/m4"
    manifest=read(work/"manifest.json")
    key=E.digest(manifest)
    _,formal=E.splits(base)
    check(E.digest(formal)==manifest['formal'], 'M4 formal split drift')
    orig=E.original(base,formal)
    check(E.digest([orig[k] for k in sorted(orig)])==manifest['raw_source'], 'M4 source drift')
    out={}
    for r in formal:
        q=r['qid']
        p=work/f"formal/plan/{q}.json"
        plans=E.cached(p,[key,'formal','plan',q])
        b=E.cached(work/f"formal/body/{q}.json",[key,'formal','body',q,E.hashfile(p)])
        check(len(plans)==len(b)==2 and all(z['qid']==q for z in plans+b),'M4 record drift')
        for z,t in zip(b,plans):
            check(z['prompt_hash']==E.digest(r['user']+'\n\nUse this writing outline:\n'+t['answer']), 'prompt mismatch')
        out[q]=(r['dataset'],r['domain'],b)
    check(len(out)==60,'M4 qid count')
    return out

def inventory(base, stage, news_only):
    """Index legal cells and text. A missing/short answer is excluded at topic level."""
    from text_ops import clean, window
    m4={} if news_only else get_m4(base)
    bodies, eligible, f9, f11, tags = {}, {}, {}, {}, {}
    for ds in (("RAID",) if news_only else DS):
        old=base/'runs/P01'
        test=byid(lines(old/f'splits/{ds}-test.jsonl'))
        check(len(test)==300,'incomplete test')
        select={q for q,r in test.items() if q in m4}
        if not news_only:
            check(len(select)==30 and all(m4[q][:2]==(ds,test[q]['domain']) for q in select),'wrong M4 keys')
            f9[ds]=sorted(select)
        news={q for q,r in test.items() if r['domain']=='news'} if ds=='RAID' and stage=='s2' else set()
        if ds=='RAID' and stage=='s2':
            check(len(news)==100,'news source size')
            f11[ds]=sorted(news)
        history={}
        for mode in GEN:
            rows=byid(r for p in sorted((old/f'generations/test/{ds}/{mode}').glob('*.jsonl')) for r in lines(p))
            check(rows.keys()==test.keys(),'incomplete raw inputs')
            for q in select|news:
                r=rows[q]
                check((r['dataset'],r['condition'],r['domain'])==(ds,mode,test[q]['domain']), 'raw labels')
                history[q,mode]=r
        for q in sorted(select|news):
            tags[ds,q]=test[q]['domain']
            for mode in (BODY if q in select else GEN):
                r=history[q,mode] if mode in GEN else m4[q][2][BODY.index(mode)-3]
                check(type(r['natural']) is bool, 'natural flag')
                txt=clean(r['answer'])[0]
                for w in (tuple(WINS) if q in news and mode in GEN else ('W150',)):
                    z=window(txt,WINS[w])
                    k=(ds,w,q,mode)
                    eligible[k]='not_natural' if not r['natural'] else ('short' if not z else 'ok')
                    if eligible[k]=='ok':
                        bodies[k]=z
    return bodies,eligible,f9,f11,tags

def historical(base, stage, news_only):
    """Raw cache values keyed by dataset/window/question/condition."""
    from text_ops import window
    scores, domains, clipped = {}, {}, {}
    for ds in (("RAID",) if news_only else DS):
        wanted=tuple(WINS) if ds=='RAID' and stage=='s2' else ('W150',)
        if stage=='s2':
            from s2_recheck import read_cache
            cache,_=read_cache(base,ds,'S2')
            for w in wanted:
                for mode in HUM+GEN[:2]:
                    for q,(dom,x,tr,_,_) in cache[w,mode].items():
                        k=(ds,w,q,mode)
                        scores[k]=[x]
                        clipped[k]=int(tr)
                        check(domains.setdefault((ds,q),dom)==dom,'S2 domain drift')
        else:
            for p in sorted((base/f'runs/P01d/scores/base/{stage.upper()}/{ds}/P0').glob('*.jsonl')):
                for r in lines(p):
                    q,mode=r['qid'],r['condition']
                    k=(ds,'W150',q,mode)
                    check(k not in scores and mode in HUM+GEN[:2], 'duplicate score/mode')
                    scores[k]=[float(r['lapd']),float(r['fast'])]
                    check(domains.setdefault((ds,q),r['domain'])==r['domain'],'pair domain drift')
        groups=[]
        for mode in HUM+('test',):
            labels=byid(lines(base/f'runs/P01/splits/{ds}-{mode}.jsonl'))
            groups.append(set(labels))
            if mode=='test':
                continue
            for w in wanted:
                expected={q:r['domain'] for q,r in labels.items() if window(r['cleaned'],WINS[w])}
                actual={q:domains[ds,q] for d,w0,q,c in scores if (d,w0,c)==(ds,w,mode)}
                check(expected==actual and len(actual)>0,'human score availability drift')
        check(sum(map(len,groups))==len(set.union(*groups)), 'split overlap')
    check(all(np.isfinite(x).all() for x in scores.values()),'nonfinite historical scores')
    return scores,domains,clipped

def load_scorer(base,stage):
    import torch
    from text_ops import seed_for
    check(os.environ.get('CUDA_VISIBLE_DEVICES') and torch.cuda.device_count()==(1 if stage=='s2' else 2),
          'require explicit GPU allocation')
    if stage=='s2':
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        folder=base/'models/p01/dactyl-modernbert-base-finetuned'
        tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(
            folder,torch_dtype='auto',local_files_only=True).cuda().eval()
        check(next(model.parameters()).dtype==torch.float32,'S2 dtype')
        @torch.inference_mode()
        def score(k,text):
            limit=512 if k[1]=='W150' else 2048
            x=tok([text],return_tensors='pt',truncation=True,max_length=limit,
                  padding=True,return_token_type_ids=False).to('cuda')
            val=model(**x).logits
            check(val.numel()==1,'S2 label shape')
            return [float(val.item())],int(len(tok(text,verbose=False)['input_ids'])>limit)
    else:
        from m2_templates import Pair
        pair=Pair(stage.upper())
        @torch.inference_mode()
        def score(k,text):
            ds,w,q,mode=k
            ids=pair.tok.encode(text,add_special_tokens=False)
            check(w=='W150' and len(ids)>1 and ids==pair.bt.encode(text,add_special_tokens=False),'tokenizer mismatch')
            values=pair.stats(*pair.forward([],ids),seed_for('p01d-paired',ds,q,mode,w))
            return [float(values['lapd']),float(values['fast'])],None
    return score

def anchors(bodies,tags):
    seen=set()
    for k in sorted(bodies):
        ds,w,q,mode=k
        group=(ds,w,tags[ds,q],mode)
        if mode in GEN[:2] and group not in seen:
            seen.add(group)
            yield k

def cache_value(path,key,score,k,txt):
    if path.exists():
        r=read(path)
        check(r['key']==key and digest(r['payload'])==r['sha256'],'cache integrity')
        return r['payload']
    check(score is not None, 'missing private count or parity cache')
    values,clip=score(k,txt)
    payload=[values,clip]
    put(path,enc(dict(key=key,payload=payload,sha256=digest(payload))))
    return payload

def acquire(a,stage,generate_scores):
    bodies,eligible,f9,f11,tags=inventory(a.base,stage,a.news_only)
    scores,domains,clip=historical(a.base,stage,a.news_only)
    for k,reason in eligible.items():
        if k[3] in GEN[:2]:
            check((k in scores)==(reason=='ok'),'eligibility differs from cached historical AI')
            if k in scores:
                check(domains[k[0],k[2]]==tags[k[0],k[2]],'AI domain drift')
    hist=digest([(k,scores[k],domains[k[0],k[2]],clip.get(k)) for k in sorted(scores)])
    source=digest([stage,a.news_only,hist,[(k,eligible[k],digest(bodies.get(k))) for k in sorted(eligible)]])
    directory=a.work/stage
    lock=directory/'source.json'
    if generate_scores and not lock.exists():
        put(lock,enc(source))
    check(read(lock)==source,'source drift')
    scorer=load_scorer(a.base,stage) if generate_scores else None
    ref=list(anchors(bodies,tags))
    new=sorted(k for k in bodies if k[-1] not in GEN[:2])
    check(ref and new,'no paired anchors or new observations')
    errors=[]
    forwards=0
    for k in ref+new:
        key=digest([source,k])
        path=directory/(digest(k)+'.json')
        forwards += int(not path.exists())
        values,tr=cache_value(path,key,scorer,k,bodies[k])
        check(len(values)==len(FAMILIES[stage]) and np.isfinite(values).all(), 'new score issue')
        if k in scores:
            err=float(np.max(np.abs(np.array(values)-scores[k])))
            check(tr==clip.get(k) and err<=(1e-3 if stage=='s2' else 1e-4),
                  f"{stage} anchor drift {err:.8g}, inspect precision and inputs before resuming")
            errors.append(err)
        else:
            scores[k]=values
            domains[k[0],k[2]]=tags[k[0],k[2]]
            clip[k]=tr
    if generate_scores:
        put(a.out/'visible_run.json',enc(dict(stage=stage, source_sha256=source,
            news_only=a.news_only, new_scores=len(new), anchor_n=len(ref),
            anchor_max_abs=max(errors), forward_calls_this_invocation=forwards,
            cache_hits=len(ref)+len(new)-forwards, algorithm_count=len(FAMILIES[stage]))))
    return (scores,domains,clip), (eligible,f9,f11,tags)


def draw_indices(labels,rng,count):
    labels=np.asarray(labels)
    groups=[np.flatnonzero(labels==v) for v in np.unique(labels)]
    return np.concatenate([rng.choice(g,(count,len(g))) for g in groups],axis=1)

def auc_batch(test, x, it, iq):
    """Ties receive half credit. EQ replicates via shared per-question indices."""
    b,h=it.shape
    out=[]
    for j in range(test.shape[1]):
        order=np.argsort(test[:,j],kind="stable")
        rank=np.empty(h,int)
        rank[order]=np.arange(h)
        hist=np.bincount((rank[it]+np.arange(b)[:,None]*h).ravel(),minlength=b*h).reshape(b,h)
        cdf=np.column_stack((np.zeros(b),np.cumsum(hist,axis=1)))
        s=test[order,j]
        ai=x[iq,:,j]
        r=np.arange(b)[:,None,None]
        left=cdf[r,np.searchsorted(s,ai,'left')]
        right=cdf[r,np.searchsorted(s,ai,'right')]
        out.append((left+right).mean(axis=1)/(2*h))
    return np.stack(out,axis=-1)

def effects(z):
    # z: replicate by body by detector. Average outcomes, never the detector scores.
    off,a,b=z[:,0],z[:,1],z[:,2]
    if z.shape[1]==3:
        return dict(OFF=off,ON_A=a,ON_B=b,A_minus_OFF=a-off,B_minus_OFF=b-off,B_minus_A=b-a)
    check(z.shape[1]==5,'unexpected answer count')
    think=(a+b)/2
    plan=(z[:,3]+z[:,4])/2
    return dict(OFF=off,think=think,plan=plan,think_minus_OFF=think-off,
                plan_minus_OFF=plan-off,think_minus_plan=think-plan)

def bootstrap(x,cal,test,labs,reps,seed):
    check(x.ndim==3 and x.shape[2]==cal.shape[1]==test.shape[1],'axis mismatch')
    check([len(z) for z in labs]==[len(x),len(cal),len(test)] and min(map(len,labs))>0,'empty or misaligned group')
    rng=np.random.default_rng(seed)
    chunks=defaultdict(list)
    for start in range(0,reps+1,32):
        b=min(32,reps+1-start)
        iq,ic,it=[draw_indices(z,rng,b) for z in labs]
        if start==0:
            for idx in (iq,ic,it):
                idx[0]=np.arange(idx.shape[1])
        cut=np.quantile(cal[ic],.99,axis=1)
        fpr=(test[it]>cut[:,None,:]).mean(axis=1)
        tpr=(x[iq]>cut[:,None,None,:]).mean(axis=1)
        auc=auc_batch(test,x,it,iq)
        chunks['threshold','human'].append(cut)
        chunks['FPR','human'].append(fpr)
        for metric,u in (('TPR',tpr),('AUROC',auc)):
            for name,v in effects(u).items():
                chunks[metric,name].append(v)
    return {k:np.concatenate(v) for k,v in chunks.items()}

def cohort(store,eligible,labels,ds,w,ids,kind,reps,seed):
    news=(kind=='F11')
    methods=[m for stage in store for m in FAMILIES[stage]]
    modes=GEN if news else BODY
    coverage=[]
    valid=[]
    for q in ids:
        keys=[(ds,w,q,c) for c in modes]
        if all(eligible[k]=='ok' for k in keys):
            valid.append(q)
            check(all(k in s for s,_,_ in store.values() for k in keys),'missing detector score')
    check(valid and {labels[ds,q] for q in valid}=={labels[ds,q] for q in ids},'empty data stratum')
    for c in modes:
        counts={t:sum(eligible[ds,w,q,c]==t for q in ids) for t in ('ok','not_natural','short')}
        clipped=sum(store['s2'][2][ds,w,q,c] for q in valid) if 's2' in store else None
        coverage.append(dict(task=kind,dataset=ds,window=w,condition=c,n_assigned=len(ids),
                             paired_n=len(valid),s2_truncated_paired=clipped,**counts))

    def combine(key):
        return [z for scores,_,_ in store.values() for z in scores[key]]
    def people(mode):
        split=[{q:domains[d,q] for d,t,q,c in scores if (d,t,c)==(ds,w,mode)
                and (not news or domains[d,q]=='news')} for scores,domains,_ in store.values()]
        check(all(u==split[0] for u in split),'human ID or domain mismatch')
        y=sorted(split[0])
        return np.array([combine((ds,w,q,mode)) for q in y]),[split[0][q] for q in y]
    cal,lcal=people('calibration')
    test,ltest=people('human_test')
    check(len(cal)>=100,'insufficient calibration')
    x=np.array([[combine((ds,w,q,c)) for c in modes] for q in valid])
    labs=([labels[ds,q] for q in valid],lcal,ltest)
    boot=bootstrap(x,cal,test,labs,reps,seed)
    meta=dict(task=kind,dataset=ds,window=w,domain='news' if news else 'ALL',
              n=len(valid),n_cal=len(cal),n_test=len(test),reps=reps,target_fpr=.01)
    return methods,meta,boot,coverage

def table(methods,meta,boot):
    out=[]
    for (metric,name),values in boot.items():
        if metric=='threshold' and meta['dataset']=='equal':
            continue
        pp=(metric=='TPR' and '_minus_' in name)
        unit='pp' if pp else ('raw' if metric=='threshold' else ('auc' if metric=='AUROC' else 'rate'))
        for j,det in enumerate(methods):
            a=values[:,j]*(100 if pp else 1)
            lo,hi=np.quantile(a[1:],[.025,.975])
            fp=None
            if metric=='FPR' and meta['dataset']!='equal':
                fp=round(float(a[0])*meta['n_test'])
            out.append(dict(**meta,detector=det,metric=metric,contrast=name,units=unit,
                            estimate=a[0],lo=lo,hi=hi,held_fp=fp,status='exploratory'))
        if (meta['task']=='F9' and metric in ('TPR','AUROC') and '_minus_' in name and
                set(FAMILIES['q']+FAMILIES['l'])<=set(methods)):
            # Difference of deltas on identical bootstrap draws for the four scorer/algorithm cells.
            fq,fl,lq,ll=[values[:,methods.index(k)] for k in ('fast_Q','fast_L','lapd_Q','lapd_L')]
            a=((fq-fl)-(lq-ll))*(100 if pp else 1)
            lo,hi=np.quantile(a[1:],[.025,.975])
            out.append(dict(**meta,detector='J_QL',metric=metric,contrast=name,units=unit,
                            estimate=a[0],lo=lo,hi=hi,held_fp=None,status='exploratory'))
    return out

def summary(a,stages):
    store={}
    f9out,f11out,coverage=[],[],[]
    for stage in stages:
        result,(seen,subjects,news,tag)=acquire(a,stage,False)
        if store:
            check(f9==subjects,'inconsistent source cohorts')
            check(all(eligible.get(k)==v for k,v in seen.items() if k in eligible),'inconsistent eligibility')
            check(all(tags.get(k)==v for k,v in tag.items() if k in tags),'stratum drift')
        else:
            eligible,f9,tags={},{},{}
        eligible.update(seen)
        tags.update(tag)
        f9=subjects
        if stage=='s2':
            f11=news
        store[stage]=result
    if not a.news_only:
        paired=[]
        for i,ds in enumerate(DS):
            methods,meta,boot,cov=cohort(store,eligible,tags,ds,'W150',f9[ds],'F9',a.reps,a.seed+100+i)
            paired.append((meta,boot))
            f9out.extend(table(methods,meta,boot))
            coverage.extend(cov)
        equal=dict(paired[0][0],dataset='equal')
        for k in ('n','n_cal','n_test'):
            equal[k]=sum(m[k] for m,_ in paired)
        f9out.extend(table(methods,equal,{k:(paired[0][1][k]+paired[1][1][k])/2 for k in boot if k[0]!='threshold'}))
    if 's2' in stages:
        for i,w in enumerate(WINS):
            methods,meta,boot,cov=cohort({'s2':store['s2']},eligible,tags,'RAID',w,f11['RAID'],'F11',a.reps,a.seed+200+i)
            f11out.extend(table(methods,meta,boot))
            coverage.extend(cov)
    available=','.join(stages)
    for name,rows in [('visible_coverage',coverage),('visible_f9',f9out),('visible_f11',f11out)]:
        if not rows:
            rows=[dict(status='news_only_no_M4' if name=='visible_f9' else 'no_completed_s2')]
        csvout(a.out/(name+'.csv'),[dict(included=available,**r) for r in rows])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base','out','work'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261212)
    p.add_argument('--reps',type=int,default=5000)
    p.add_argument('--stage',choices=('q','l','s2','summary'),required=True)
    p.add_argument('--include',default='q,l,s2')
    p.add_argument('--news-only',action='store_true')
    a=p.parse_args()
    stages=a.include.split(',') if a.stage=='summary' else [a.stage]
    check(len(set(stages))==len(stages) and set(stages)<=set(FAMILIES),'invalid stage subset')
    check(not a.news_only or stages==['s2'],'news-only requires s2 alone')
    a.base=a.base.resolve()
    check(a.reps>0 and Path(os.environ['BASE_DIR']).resolve()==a.base,'BASE_DIR mismatch')
    for path in (a.out,a.work):
        check(path.resolve().is_relative_to((a.base/'runs').resolve()) and
              path.resolve().relative_to(a.base/'runs').parts[0].lower().startswith('p01f'),'new P01f outputs only')
        path.mkdir(parents=True,exist_ok=True)
    if a.stage=='summary':
        summary(a,stages)
    else:
        acquire(a,a.stage,True)

if __name__=='__main__':
    main()

