"""Read-only, CPU S2 diagnostics. Defaults to the school P01d raw-logit cache.
S1 is a historical, potentially training-exposed *probability* comparator.
"""
from pathlib import Path
from collections import defaultdict
import argparse, hashlib, csv, json
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_curve

MODES = ('OFF','ON25','ON50','ON100')
WIN = ('W150','W300','full')
PAIRS = ('OFF','ON100')
HUM = ('calibration','human_test')
H = .01

def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def savecsv(path,rows):
    need(rows,'no rows for '+str(path))
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def read_cache(base,ds,name):
    s2=name=='S2'
    roots=[(base/f'runs/P01d/scores/S2/{ds}/{lim}',lim) for lim in (512,2048)] if s2 else [(base/f'runs/P01/scores/main/{ds}/S1',768)]
    rows=defaultdict(dict)
    source=hashlib.sha256()
    for folder,lim in roots:
        paths=sorted(folder.glob('*.jsonl'))
        need(paths,'missing '+str(folder))
        for p in paths:
            raw=p.read_bytes()
            source.update(str(p.relative_to(base)).encode()+b'\0'+hashlib.sha256(raw).digest())
            for line in raw.splitlines():
                r=json.loads(line)
                w,c,q,d=r['window'],r['condition'],r['qid'],r['domain']
                if w not in WIN or c not in HUM+MODES:
                    continue
                if s2 and lim!=(512 if w=='W150' else 2048):
                    continue
                need(isinstance(r['natural'],bool),'expected bool natural')
                z=rows[w,c]
                need(q not in z,'duplicate score key '+str((ds,name,w,c)))
                val=float(r['raw' if s2 else 'score'])
                need(np.isfinite(val) and (s2 or 0<=val<=1),'invalid score')
                if s2:
                    need(type(r['truncated']) is bool and (r['length']>lim)==r['truncated'],'truncation mismatch')
                z[q]=(d,val,r.get('truncated'),r['natural'],r.get('length'))
    for w in WIN:
        for c in HUM+PAIRS:
            need(rows.get((w,c)),'missing window or mode '+str((w,c)))
        ids=[set(rows[w,c]) for c in (*HUM,'OFF')]
        need(sum(map(len,ids))==len(set.union(*ids)), 'qid crosses splits')
    for w,c in list(rows):
        rows[w,c]={q:v for q,v in rows[w,c].items() if v[3]}
    return rows,source.hexdigest()

def eligible(rows,windows,modes,unclipped=False):
    def ids(w,c):
        return {q for q,v in rows.get((w,c),{}).items() if not unclipped or v[2] is False}
    common=set.intersection(*(ids(w,c) for c in modes for w in windows))
    human=[set.intersection(*(ids(w,c) for w in windows)) for c in HUM]
    for qq,cc in [(common,modes),*[(x,[c]) for x,c in zip(human,HUM)]]:
        for q in qq:
            need(len({rows[w,c][q][0] for c in cc for w in windows})==1,'domain mismatch')
    return [sorted(y) for y in [common,*human]]

def auc(held,ai):
    h=np.sort(held)
    return float((np.searchsorted(h,ai,'left')+np.searchsorted(h,ai,'right')).mean()/(2*len(h)))

def partial(held,ai):
    f,t,_=roc_curve(np.r_[np.zeros(len(held)),np.ones(len(ai))],np.r_[held,ai],drop_intermediate=False)
    k=np.searchsorted(f,H,'right')
    x=np.r_[f[:k],H]
    y=np.r_[t[:k],np.interp(H,f,t)]
    return float(np.sum(np.diff(x)*(y[:-1]+y[1:])*.5)/H)

def split_arrays(rows,w,ids,modes):
    ans,cal,test=ids
    def values(c,q,k=1):
        return np.array([rows[w,c][i][k] for i in q])
    x=np.array([values(c,ans) for c in modes],dtype=float).T
    return (x,values(HUM[0],cal),values(HUM[1],test)),(values('OFF',ans,0),values(HUM[0],cal,0),values(HUM[1],test,0))

def contrast(x,h,t):
    # For a domain, h is its own calibration sample. Test humans are independent.
    off,on=x[:,0],x[:,-1]
    cut=np.quantile(h,.99)
    return (float(np.mean(on>cut)-np.mean(off>cut)),auc(t,on)-auc(t,off))

def metrics(rows,ds,name,cohort,w,modes,ids,reps,ci=False):
    (x,h,t),(dx,dh,dt)=split_arrays(rows,w,ids,modes)
    doms=(['books','news','wiki'] if ds=='RAID' else [])
    idx={'ALL':np.ones(len(dx),bool),**{d:dx==d for d in doms}}
    tags=dict(detector=name,dataset=ds,cohort=cohort,window=w,score='raw' if name=='S2' else 'probability',
              limit=(512 if w=='W150' else 2048) if name=='S2' else 768,
              training_exposure='RAID_in_training_metadata_split_unspecified' if ds=='RAID' and name=='S1' else 'not_verified')
    for d,ai_mask in idx.items():
        xx=x[ai_mask]
        tt=t if d=='ALL' else t[dt==d]
        for protocol in (['pooled'] if d=='ALL' else ['self','pooled']):
            use=dh==d if protocol=='self' else np.ones(len(h),bool)
            hh=h[use]
            row=dict(**tags,domain=d,protocol=protocol,n=len(xx),n_cal=len(hh),n_test=len(tt),target_fpr=H,
                     tail_expectation=H*len(hh),score_direction='high_AI',ci_reps=0)
            if min(len(xx),len(hh),len(tt))==0:
                yield dict(**row,status='no_common_support')
                continue
            status='ok'
            if len(hh)<100:
                status='insufficient_calibration'
            if d=='wiki' and protocol=='self' and w=='W300':
                status='insufficient_calibration'
            row['status']=status
            if status=='ok':
                tau=float(np.quantile(hh,.99))
                fp=int(np.sum(tt>tau))
                ci_fp=binomtest(fp,len(tt)).proportion_ci()
                row.update(threshold=tau,held_fp=fp,held_fpr=fp/len(tt),
                           fpr_lo=ci_fp.low,fpr_hi=ci_fp.high,ties=int(np.sum(hh==tau)))
            ci_run=ci and status=='ok' and (protocol=='self' or d=='ALL') and reps>0
            for i,c in enumerate(modes):
                v=xx[:,i]
                row[c+'_auc']=auc(tt,v)
                row[c+'_avgTPR_0_1pct']=partial(tt,v)
                if status=='ok':
                    row[c+'_tpr']=float(np.mean(v>tau))
                if name=='S2':
                    qids=np.asarray(ids[0])[ai_mask]
                    row[c+'_n_truncated']=sum(rows[w,c][q][2] for q in qids)
                    row[c+'_median_tokens']=float(np.median([rows[w,c][q][4] for q in qids]))
            row['delta_auc']=row['ON100_auc']-row['OFF_auc']
            if status=='ok':
                row['delta_tpr_pp']=100*(row['ON100_tpr']-row['OFF_tpr'])
            if ci_run:
                rng=np.random.default_rng(20261212)
                labs=(dx[ai_mask],dh[use],dt if d=='ALL' else dt[dt==d])
                groups=[[np.flatnonzero(z==v) for v in sorted(set(z))] for z in labs]
                def redraw(z,strata):
                    return z[np.concatenate([rng.choice(ii,len(ii)) for ii in strata])]
                draws=np.array([contrast(*(redraw(z,ss) for z,ss in zip((xx,hh,tt),groups))) for _ in range(reps)])
                (a,b),(c0,d0)=np.quantile(draws,[.025,.975],axis=0)
                row.update(delta_tpr_lo_pp=100*a,delta_tpr_hi_pp=100*c0,delta_auc_lo=b,delta_auc_hi=d0,ci_reps=reps)
            yield row

def parity(rows,report,ds,name):
    def read(f):
        with (report/f).open(encoding='utf-8',newline='') as stream:
            return list(csv.DictReader(stream))
    out=[]
    if name=='S2':
        src=[r for r in read('m1_s2_rescore.csv') if r['dataset']==ds and r['variant']=='raw']
        if ds=='RAID':
            domains=[r for r in read('m1_s2_raid_3protocols.csv') if r['variant']=='raw']
    else:
        src=[r for r in read('m1_auroc_and_fpr.csv') if r['dataset']==ds and r['detector']==name and r['fpr_target'] and float(r['fpr_target'])==H and not r['sensitivity']]
    for x in rows:
        if x['cohort']!='native' or (x['domain']!='ALL' and name=='S1'):
            continue
        if name=='S2':
            g=src if x['domain']=='ALL' else [r for r in domains if r['domain']==x['domain'] and r['protocol']==x['protocol']]
            q=[r for r in g if r['window']==x['window'] and int(r['limit'])==x['limit']]
            fields={'off':'OFF_tpr','on':'ON100_tpr','threshold':'threshold','fpr':'held_fpr','auc_off':'OFF_auc','auc_on':'ON100_auc','n':'n','n_cal':'n_cal','n_test':'n_test'}
        else:
            q=[r for r in src if r['window']==x['window']]
            fields={'threshold':'threshold','held_fpr':'held_fpr','common':'n','OFF_auc_held':'OFF_auc','ON100_auc_held':'ON100_auc'}
        need(len(q)==1, 'no unique historical reference for '+str((name,ds,x['window'],x['domain'])))
        ref=q[0]
        checks=[abs(float(ref[k])-x[key]) for k,key in fields.items() if ref.get(k) and key in x]
        if ref.get('delta') and 'delta_tpr_pp' in x:
            checks.append(abs(float(ref['delta'])-x['delta_tpr_pp']/100))
        need(checks and max(checks)<1e-7,'raw/reference mismatch '+str((ds,name,x['window'],x['domain'],x['protocol'],checks)))
        out.append(dict(dataset=ds,detector=name,window=x['window'],domain=x['domain'],protocol=x['protocol'],checked=len(checks),max_error=max(checks)))
    return out

def compute(base,ds,name,reps):
    rows,digest=read_cache(base,ds,name)
    out=[]
    for w in WIN:
        items=[('native',PAIRS,[w],False),('same_ids_windows',PAIRS,WIN,False)]
        if name=='S2':
            items.append(('same_ids_windows_unclipped',PAIRS,WIN,True))
        if all(rows.get((w,c)) for c in MODES):
            items.append(('same_ids_dose',MODES,[w],False))
        for tag,modes,windows,unclipped in items:
            ids=eligible(rows,windows,modes,unclipped)
            out.extend(metrics(rows,ds,name,tag,w,modes,ids,reps,tag=='native'))
    for x in out:
        x['n_cal_status']='exploratory_tail' if x['n_cal']*H<10 else 'reported'
        x['input_sha256']=digest
    return out,parity(out,base/'runs/P01d/report',ds,name)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reps',type=int,default=2000)
    p.add_argument('--detector',choices=['S1','S2','both'],default='both')
    a=p.parse_args()
    need(a.reps>=1,'use at least one bootstrap replicate')
    need(a.out.resolve().is_relative_to(a.base.resolve()/'runs/P01e_A_v2'),'Use P01e_A_v2')
    a.out.mkdir(exist_ok=True,parents=True)
    errors=[]
    for name in (['S2','S1'] if a.detector=='both' else [a.detector]):
        for ds in ['RAID','HC3']:
            try:
                rows,comparisons=compute(a.base,ds,name,a.reps)
                savecsv(a.out/f'supervised_{name}_{ds}.csv',rows)
                savecsv(a.out/f'parity_{name}_{ds}.csv',comparisons)
            except Exception as exc:
                errors.append(f'{name}/{ds}: {type(exc).__name__} {exc}')
    if errors:
        raise SystemExit('\n'.join(errors))
if __name__=='__main__':
    main()
