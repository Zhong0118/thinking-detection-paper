import itertools
import re
import unicodedata
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve,cohen_kappa_score
from scipy.stats import spearmanr
from statistics_p01 import aligned,boot,cp,interval
from text_ops import seed_for
from common import *

HUM=("calibration","human_test")
PAIR=("OFF","ON100")
def inputs(ds):
    splits={s:read(OLD/f"splits/{ds}-{s}.jsonl") for s in (*HUM,"test","warm")}
    logs=[]
    excluded=set()
    for a,b in itertools.combinations(splits,2):
        def keys(s,f):return {f(r) for r in splits[s]}
        for typ,func in (("qid",lambda r:r['qid']),("domain_title",lambda r:(r['domain'] if ds=='RAID' else '',r['title'])),("global_title",lambda r:r['title']),("normalized_title",lambda r:re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',r['title']).casefold()))):
            shared=keys(a,func)&keys(b,func)
            logs.append(dict(dataset=ds,a=a,b=b,key=typ,count=len(shared),overlap=json.dumps(sorted(shared),ensure_ascii=False)))
            if typ=="qid":assert not shared
            if typ=="domain_title" and shared:
                assert (ds,a,b,len(shared))==("RAID",*HUM,6)
                excluded={r['qid'] for r in splits[b] if func(r) in shared}
    return {r['qid']:r for v in splits.values() for r in v},logs,excluded

def records(ds,meta):
    from m1_provenance import INDEX
    provenance=json.loads(INDEX.read_text()) if INDEX.exists() else {}
    def make(r,d,w,k,version,value):
        c=r['condition']; q=r['qid']; human=c in HUM
        return dict(dataset=ds,split=c if human else "test",qid=q,source_id=provenance.get("ids",{}).get(q,meta[q].get("source_id")),domain=r['domain'],window=w,generator="human" if human else "Qwen3-8B",mode="ON100" if c=="ON100-B" else c,sample_idx=int(c=="ON100-B"),decode_cfg="NA" if human else "0.6/0.95/20",template_hash=provenance.get("templates",{}).get(c),detector_ver=d,context=k,input_variant=version,score_variant="P01",max_length={"D3":512,"D4":1025,"S1":768,"S2":512}.get(d),forward_dtype={"D3":"bf16","D1":"fp16","D2":"fp16","D4":"fp16","S1":"fp32","S2":"fp32"}.get(d,"bf16"),scoring_protocol="P01 deployment" if k=="answer" else "P01 mask targets 2:end",score_dir="high_is_AI",score=value,valid=r.get("natural",True),exclude_reason="" if r.get("natural",True) else "length_limit",condition=c,think_tokens=r.get("think_tokens",0))
    for p in (OLD/f"scores/main/{ds}").glob("*/*.jsonl"):
        for r in read(p):yield make(r,p.parent.name,r['window'],"answer","clean",r['score'])
    for p in (OLD/"whitebox").glob(f"*/{ds}/*/*.json"):
        r=json.loads(p.read_text())
        for s in r["scores"]:yield make(r,p.parents[2].name,p.parent.name,s['context'],s['version'],s['score'])

from roc_stats import discr,low

def arrays(v):
    q,ai=aligned([v],PAIR)
    return q,ai[0],np.array(list(v[HUM[0]].values())),np.array(list(v[HUM[1]].values()))
def grid(v,meta):
    q,(x,y),h,t=arrays(v)
    rng=np.random.default_rng(seed_for("p01d_auc",*meta.values()))
    draws=[]
    for _ in range(2000):
        i=rng.integers(len(q),size=len(q)); hh=np.sort(t[rng.integers(len(t),size=len(t))])
        def auc(a):return (np.searchsorted(hh,a[i],'left')+np.searchsorted(hh,a[i],'right')).mean()/(2*len(hh))
        draws.append(auc(y)-auc(x))
    common={}
    for c,z in zip(PAIR,(x,y)):
        common.update({f'{c}_auc_original':discr(h,list(v[c].values())),f'{c}_auc_common_cal':discr(h,z),f'{c}_auc_held':discr(t,z),f'{c}_avgTPR_0_1pct':low(t,z)})
    for f in (.001,.005,.01,.02,.05):
        k=np.quantile(h,1-f); a,b=x>k,y>k;fp=int((t>k).sum())
        yield dict(**meta,**common,fpr_target=f,common=len(q),threshold=k,tail_n=len(h)*f,ties=sum(h==k),n00=sum(~a&~b),n01=sum(~a&b),n10=sum(a&~b),n11=sum(a&b),delta=b.mean()-a.mean(),held_fpr=fp/len(t),held_ci=cp(fp,len(t)),delta_auc=discr(t,y)-discr(t,x),delta_auc_ci=interval(draws),loo_threshold_low=np.quantile(np.sort(h)[:-1],1-f),loo_threshold_high=np.quantile(np.sort(h)[1:],1-f))

def missing_full_rows():
    return [dict(dataset=ds,window='full',detector=d,context=k,status='MISSING')
            for ds in ('RAID','HC3') for d in ('W1','W2','W3') for k in ('C0','C1')]

def run():
    audits=[]; grids=[]; cross=[]; stability=[];frames=[];rep=[]
    original=json.loads((OLD/"report/metrics.json").read_text())['deployment']
    for ds in ("RAID","HC3"):
        meta,log,excluded=inputs(ds);audits+=log
        frame=pd.DataFrame.from_records(records(ds,meta))
        frames.append(frame)
        for (w,d,k),g in frame[frame.valid & frame.input_variant.eq("clean")].groupby(['window','detector_ver','context']):
            v={c:dict(zip(z.qid,z.score)) for c,z in g.groupby("condition")}
            m=dict(dataset=ds,window=w,detector=d,context=k)
            if k=="answer":
                keys,pt,res=boot([v],list(PAIR),[ds,w,d])
                orig=original[ds][w]["detectors"][d]
                tau=np.quantile(list(v['calibration'].values()),.99)
                counts=np.rint(pt[0]*len(keys)).astype(int).tolist()
                assert abs(tau-orig['threshold'])<1e-12 and abs((pt[0,1]-pt[0,0])-orig['delta'])<1e-12
                assert np.allclose(interval(res[:,0,1]-res[:,0,0]),orig['ci'],rtol=0,atol=1e-12)
                if (ds,w,d)==('RAID','W150','D1'):assert [len(keys),*counts]==[299,280,263]
                if (ds,w,d)==('HC3','W150','D2'):assert [len(keys),*counts]==[300,296,280]
                rep.append(dict(**m,n=len(keys),off=counts[0],on=counts[1],threshold=tau))
            grids.extend(grid(v,m))
            if ds=="RAID":
                vf={**v,'human_test':{q:x for q,x in v['human_test'].items() if q not in excluded}}
                grids.extend(grid(vf,dict(**m,sensitivity="heldout_title_deduplicated")))
        wb=frame[frame.valid & frame.input_variant.eq('clean') & frame.detector_ver.eq('W3')]
        for w,g in wb.groupby('window'):
            p=g.pivot(index=['qid','condition'],columns='context',values='score').dropna()
            by={c:z.droplevel('condition') for c,z in p.groupby(level='condition')}
            keys=sorted(set.intersection(*(set(by[c].index) for c in (*PAIR,'ON100-B'))))
            for k,j in itertools.product(('C0','C1'),repeat=2):
                t=by['calibration'][j].quantile(.99)
                for c,z in by.items():
                    if c not in (*PAIR,'ON100-B',*HUM):continue
                    values=z[k] if c in HUM else z.loc[keys,k]
                    n=len(values);pos=sum(values>t)
                    cross.append(dict(dataset=ds,window=w,context=k,threshold_context=j,diagnostic=k!=j,condition=c,n=n,threshold=t,rate=pos/n,ci=cp(pos,n),mean=values.mean(),sd=values.std(),quantiles=values.quantile([.05,.1,.25,.5,.9,.95,.99,.995]).to_json()))
            t=by['calibration'].quantile(.99)
            a,b=(by[c].loc[keys]>t for c in ('ON100','ON100-B'))
            group=g[g.condition.eq('ON100')].set_index('qid')
            for q in keys:
                stability.append(dict(dataset=ds,window=w,qid=q,domain=meta[q]['domain'],think_tokens=int(group.loc[q].iloc[0].think_tokens),A_C0=a.loc[q,'C0'],A_C1=a.loc[q,'C1'],B_C0=b.loc[q,'C0'],B_C1=b.loc[q,'C1']))
            for name,l,r in [('C0_miss',~a.C0,~b.C0),('recovered',~a.C0&a.C1,~b.C0&b.C1)]:
                n=len(l);both=sum(l&r);union=sum(l|r)
                stability.append(dict(dataset=ds,window=w,measure=name,n=n,overlap=both,expected=sum(l)*sum(r)/n,jaccard=both/union if union else None,kappa=cohen_kappa_score(l,r)))
    df=pd.concat(frames)
    pk='dataset split qid window generator mode sample_idx decode_cfg detector_ver context input_variant score_variant max_length forward_dtype scoring_protocol'.split()
    assert not df.duplicated(pk).any()
    dest=RUN/"audit/samples_p01.parquet";tmp=dest.with_suffix('.tmp');df.to_parquet(tmp,index=False);tmp.replace(dest)
    assert not any(r['window']=='full' and r['detector'] in ('W1','W2','W3') for r in grids)
    grids.extend(missing_full_rows())
    for n,t in [('m1_split_audit',audits),('m1_replication',rep),('m1_auroc_and_fpr',grids),('m1_w3_cross_diag',cross),('m1_w3_prompt_stability',stability)]:table(REPORT/(n+'.csv'),t)
if __name__=='__main__':
    try:run()
    except Exception:
        failed('M1 CPU','见已落盘审计表');raise
