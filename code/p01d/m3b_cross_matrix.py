import sys
import time
import torch
import numpy as np
from m2_templates import Pair,corpus
from roc_stats import low,discr
from statistics_p01 import cp
from text_ops import seed_for,window,clean
from common import *
@torch.inference_mode()
def lock():
    pair=Pair('S')
    sample=corpus('HC3','matrix')[:10]
    problems=[]
    assert len(sample)==10
    for c,r,txt in sample:
        ids=pair.tok.encode(window(txt,150),add_special_tokens=False)
        assert ids==pair.bt.encode(window(txt,150),add_special_tokens=False)
        a,b,y=pair.forward([],ids)
        assert a.shape==b.shape and a.shape[1]==len(ids)-1
        assert np.isfinite(pair.stat(a,b,y))
        # Malformed inputs or resource failures must not silently change the primary algorithm.
        try:
            lapd=pair.stats(a,b,y,seed_for('smol-compat',r['qid']))['lapd']
        except NotImplementedError as e:
            problems.append(dict(qid=r['qid'],reason=str(e)))
            continue
        if not np.isfinite(lapd):
            problems.append(dict(qid=r['qid'],reason='nonfinite LAPD with finite paired Fast-DetectGPT'))
    spec=dict(primary='fast' if problems else 'lapd',secondary=None if problems else 'fast',
              n=10,context='P1a',window='W150',fpr=.01,dataset_weights=[.5,.5],compatibility_failures=problems)
    path=REPORT/'primary_algorithm.json'
    if path.exists():
        assert json.loads(path.read_text())==spec,'Locked algorithm differs from compatibility check'
    else:
        save(path,json.dumps(spec))
def scores(scope,f,ds,k):
    out={}
    for p in sorted((RUN/f'scores/{scope}/{f}/{ds}/{k}').glob('*.jsonl')):
        for r in read(p):
            key=(r['condition'],r['qid'])
            assert key not in out
            out[key]=r
    return out
def draw(ids,domain,rng):
    groups={}
    for i,q in enumerate(ids):groups.setdefault(domain[q],[]).append(i)
    return np.concatenate([rng.choice(idx,len(idx)) for idx in groups.values()])
def stats(dedup=False):
    from score_contract import verify_reuse
    verify_reuse()
    primary=json.loads((REPORT/'primary_algorithm.json').read_text())['primary']
    matrix=[];effects=[];valid=[];interactions={}
    for ds in ('RAID','HC3'):
        samples=read(RUN/f'splits/{ds}-S60.jsonl')
        domain={r['qid']:r['domain'] for r in samples}
        people={}
        for c in ('calibration','human_test'):
            human=read(OLD/f'splits/{ds}-{c}.jsonl');people[c]=sorted(r['qid'] for r in human);domain.update({r['qid']:r['domain'] for r in human})
        if dedup and ds=='RAID':
            excluded=overlapping_raid_test_ids()
            people['human_test']=[q for q in people['human_test'] if q not in excluded]
        raw={};eligible={r['qid'] for r in samples};shared=eligible.copy()
        reasons={}
        for c in ('OFF','ON100'):
            p01=[r for p in (OLD/f'generations/test/{ds}/{c}').glob('*.jsonl') for r in read(p) if r['qid'] in eligible]
            smol=[json.loads((RUN/f'generations/test/{c}/{q}.json').read_text()) for q in sorted(eligible)]
            for gen,records in [('Q',p01),('S',smol)]:
                assert {r['qid'] for r in records}==eligible and len(records)==len(eligible)
                reasons[gen,c]={r['qid']:('not_natural' if not r['natural'] else 'short_W150') for r in records
                                if not r['natural'] or window(clean(r['answer'])[0],150) is None}
        for f in ('Q','S','L'):
            for k in (('P0','P1a') if f=='L' else ('P0','P1a','P1b')):
                for gen,scope in [('Q','matrix' if f=='S' else 'base'),('S','smolgen')]:
                    v=scores(scope,f,ds,k)
                    assert v,(scope,f,ds,k)
                    raw[f,k,gen]=v
                    for c in ('OFF','ON100'):
                        good={q for m,q in v if m==c}&eligible
                        assert eligible-good==set(reasons[gen,c]),(f,k,gen,c,'unexpected score exclusions')
                        shared&=good
                        valid.append(dict(dataset=ds,scorer=f,context=k,generator=gen,mode=c,n=len(good),excluded=json.dumps(reasons[gen,c],sort_keys=True)))
        common=sorted(shared);assert common
        rng=np.random.default_rng(seed_for('p01d-M3-bootstrap',ds))
        def indices(ids):
            return [np.arange(len(ids))]+[draw(ids,domain,rng) for _ in range(2000)]
        qi=indices(common);ci=indices(people['calibration']);hi=indices(people['human_test'])
        for alg in (primary,'fast') if primary=='lapd' else ('fast',):
            for fpr in (.01,.005):
                for k in ('P0','P1a','P1b'):
                    vals={}
                    for f in ('Q','S','L'):
                        if (f,k,'Q') not in raw:
                            matrix.extend(dict(dataset=ds,algorithm=alg,target=fpr,context=k,scorer='L',generator=g,status='NA') for g in ('Q','S'));continue
                        human=raw[f,k,'Q']
                        h=np.array([human['calibration',q][alg] for q in people['calibration']]);t=np.array([human['human_test',q][alg] for q in people['human_test']])
                        thresholds=np.array([np.quantile(h[ix],1-fpr) for ix in ci]);fp=sum(t>thresholds[0])
                        for g in ('Q','S'):
                            v=raw[f,k,g]
                            ai=np.array([[v[c,q][alg] for q in common] for c in ('OFF','ON100')])
                            rates=np.array([(ai[:,ix]>tau).mean(1) for ix,tau in zip(qi,thresholds)])
                            auc=np.array([[discr(t[ixh],s[ix]) for s in ai] for ix,ixh in zip(qi,hi)])
                            tail=np.array([[low(t[ixh],s[ix]) for s in ai] for ix,ixh in zip(qi,hi)])
                            vals[g,f]=rates,auc,tail
                            matrix.append(dict(dataset=ds,algorithm=alg,target=fpr,context=k,scorer=f,generator=g,common=len(common),threshold=thresholds[0],held_fpr=fp/len(t),held_ci=cp(fp,len(t)),off=rates[0,0],on=rates[0,1],delta=np.diff(rates[0])[0],delta_ci=np.quantile(np.diff(rates[1:],axis=1),[.025,.975]).tolist(),auc_off=auc[0,0],auc_on=auc[0,1],avg_tpr_off=low(t,ai[0]),avg_tpr_on=low(t,ai[1])))
                    def effect(metric,z):
                        effects.append(dict(dataset=ds,algorithm=alg,target=fpr,context=k,metric=metric,value=z[0],lo=np.quantile(z[1:],.025),hi=np.quantile(z[1:],.975)))
                    for col,method in enumerate(('TPR','AUROC','avgTPR_0_1pct')):
                        row=[]
                        for g,other in [('Q','S'),('S','Q')]:
                            own=vals[g,g][col]
                            for h in (other,'L'):
                                if (g,h) not in vals:continue
                                ext=vals[g,h][col];diff=own-ext;z=diff[:,1]-diff[:,0];effect(f'{method}_{g}_own_minus_{h}_delta',z)
                                if h==other:row.append(z)
                                for m,mode in enumerate(('OFF','ON100')):effect(f'{method}_{g}_own_minus_{h}_{mode}',diff[:,m])
                            cols=[f for f in ('Q','S','L') if (g,f) in vals]
                            ords=[sorted(cols,key=lambda f:-vals[g,f][col][0,m]) for m in (0,1)]
                            effects.append(dict(dataset=ds,algorithm=alg,target=fpr,context=k,metric=f'{method}_{g}_ranks',OFF=ords[0],ON100=ords[1],reversal=all(own[0,0]>vals[g,f][col][0,0] for f in cols if f!=g) and any(own[0,1]<vals[g,f][col][0,1] for f in cols if f!=g)))
                        z=(row[0]+row[1])/2;effect(method+'_I',z);interactions[ds,alg,fpr,k,method]=z
    for alg,a,k,m in sorted({key[1:] for key in interactions}):
        interactions['equal',alg,a,k,m]=(interactions['RAID',alg,a,k,m]+interactions['HC3',alg,a,k,m])/2
    for (ds,alg,a,k,m),z in interactions.items():
        for prior in {'P0':[],'P1a':['P0'],'P1b':['P0','P1a']}[k]+([None] if ds=='equal' else []):
            v=z-interactions[ds,alg,a,prior,m] if prior else z
            effects.append(dict(dataset=ds,algorithm=alg,target=a,context=k,metric=f'{m}_I'+(f'_minus_{prior}' if prior else ''),value=v[0],lo=np.quantile(v[1:],.025),hi=np.quantile(v[1:],.975)))
    table(REPORT/('m3_cross_matrix_title_dedup.csv' if dedup else 'm3_cross_matrix.csv'),matrix+effects)
    if not dedup:table(REPORT/'m3_valid.csv',valid)
if __name__=='__main__':
    try:
        if sys.argv[1]=='lock':run_once(REPORT/'primary_algorithm.json',lock,wait=True)
        else:stats(dedup=sys.argv[1]=='title_dedup')
    except Exception:failed('M3b '+sys.argv[1],'原始交叉分数见 scores');raise
