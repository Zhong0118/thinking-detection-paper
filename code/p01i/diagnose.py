"""I4 aggregate-only reporting. joint paired draws, no thresholds inferred from test."""
from collections import defaultdict,Counter
import sys
from base_i import *
from choice_pool import human_draws,load_data,run as choose,idx
from h1_analyze import load_scores,ALGS
from joint import roc_values

def merged():
    values={v:defaultdict(dict) for v in VIEWS}
    values['legacy_h1']=load_data()
    diag=defaultdict(dict);trunc=defaultdict(set);cost=[];token_audit=[]
    for f,plan in get(R/'plans.json').items():
        root=P/f'plan_{f}'
        for fn,h in plan['sha'].items():assert sha(root/fn)==h
        status=R/f'progress_{f}.json'
        if not status.exists() or not get(status)['complete']:
            if f in EXTRA:continue
            raise RuntimeError(f+' not complete')
        status=get(status)
        bank={};time_spent=0
        for file in sorted((P/'scores'/f).glob('*.json')):
            chunk=get(file)
            assert chunk['config']==status['config']
            time_spent+=chunk['elapsed']
            for uid,row in zip(chunk['uid'],chunk['rows'],strict=True):
                assert uid not in bank and np.isfinite(list(row['scores'].values())).all()
                bank[uid]=row
        assert len(bank)==plan['n']
        counts=Counter(); tokens=defaultdict(list)
        for z in lines(root/'map.jsonl'):
            k,v=z['key'],z['view']
            if v=='legacy_h1':continue
            run,q,m=k.split('|')
            tokens[run,m,v].append((z['total'],z['actual'],z['truncated']))
            if z['truncated']:trunc[f].add(k)
            orig=z['alias']=='legacy_h1'
            counts['old' if orig else 'shared' if z['alias'] else 'new']+=1
            if orig:
                a={name:x for name,x in values['legacy_h1'][k].items() if name.endswith('_'+f)}
            else:
                row=bank[z['uid']]
                a=row['scores']
                if 'aux' in row:diag[v,k][f]=row['aux']
            assert not (a.keys() & values[v][k].keys())
            values[v][k].update(a)
        for (run,m,v),a in tokens.items():
            full,actual,tr=np.array(a).T
            token_audit.append(dict(family=f,view=v,run=run,mode=m,n=len(a),truncated=tr.sum(),
                max_tokens=full.max(),median_tokens=np.median(full),tokens=full.sum(),actual_tokens=actual.sum()))
        assert counts['new']==len(bank)
        cost.append(dict(family=f,forward_docs=counts['new'],alias_old=counts['old'],alias_new=counts['shared'],
                         anchors=plan['anchors'],job_elapsed_s=time_spent,peak_gib=status['peak_gib']))
    table(R/'gpu_cost.csv',cost);table(R/'token_audit.csv',token_audit)
    return values,diag,trunc

def wilson(fp,n):
    p=fp/n;z=1.95996398454
    a=p+z*z/(2*n);b=z*np.sqrt((p*(1-p)+z*z/(4*n))/n);d=1+z*z/n
    return (a-b)/d,(a+b)/d

def human_rows(src,view,group,det,c,h,domains):
    for a in ALPHA:
        cut=np.quantile(c,1-a)
        for d in ['ALL',*sorted(set(domains))]:
            t=h if d=='ALL' else h[domains==d]
            fp=int((t>cut).sum());n=len(t)
            lo,hi=wilson(fp,n)
            yield dict(source=src,view=view,panel=group,det=det,alpha=a,domain=d,cal=len(c),
               cutoff=cut,fp=fp,n=n,fpr=fp/n,wilson_lo=lo,wilson_hi=hi,
               ties_cal=(c==cut).sum(),ties_test=(t==cut).sum(),
               unique_cal=len(np.unique(c)),unique_test=len(np.unique(t)),
               cal_min=c.min(),cal_max=c.max(),test_min=t.min(),test_max=t.max())

def rates(info,det,c,h,x,alphas=ALPHA):
    auc,tail=roc_values(h,x,np.arange(len(h))[None],np.arange(len(x))[None],.01)
    for a in alphas:
        cut=np.quantile(c,1-a)
        off,on=(x>cut).T
        yield dict(**info,det=det,alpha=a,n=len(x),cal=len(c),held=len(h),cutoff=cut,
            fp=(h>cut).sum(),fpr=(h>cut).mean(),off=off.mean(),on=on.mean(),delta=on.mean()-off.mean(),
            lost=(off&~on).sum(),gained=(on&~off).sum(),auc_off=auc[0,0],auc_on=auc[0,1],
            meanTPR0to1_off=tail[0,0],meanTPR0to1_on=tail[0,1])

def historical():
    out=[]
    for suffix,fams in [('', 'QLS'),('-W100','QL')]:
        human=load_scores('human'+suffix,fams)
        names=[a+'_'+f for f in fams for a in ALGS]
        for run in RUNS:
            if suffix and not run.endswith('natural-1'):continue
            ai=load_scores(run+suffix,fams)
            for src in ('SE','arXiv'):
                cal,h=[np.array([v for k,v in human.items() if k[0]==src and k[3]==m]) for m in ('calibration','human_test')]
                keys=[k[:3] for k in ai if k[0]==src and k[3]=='OFF' and (*k[:3],'ON100') in ai]
                x=np.array([[ai[(*k,m)] for m in MODES] for k in keys])
                info=dict(source=src,view='legacy_h1',run=run,window='W100' if suffix else 'W150',
                          requests=2018 if src=='SE' else 2593,panel='paired')
                for j,d in enumerate(names):out.extend(rates(info,d,cal[:,j],h[:,j],x[:,:,j]))
    table(R/'legacy_overview.csv',out)
    table(R/'legacy_A_minus_L.csv',list(alignment(out)))

def alignment(rows):
    def key(r):return (r['run'],r['source'],r['view'],r['panel'],r['window'],r['alpha'],r['det'][-1])
    lookup={key(r):r for r in rows if r['det'].startswith('L_')}
    for r in rows:
        if not r['det'].startswith('A_'):continue
        l=lookup[key(r)]
        assert r['n']==l['n']
        yield dict(**{k:r[k] for k in ['run','source','view','window','panel','n','alpha']},family=r['det'][-1],
                   off=r['off']-l['off'],on=r['on']-l['on'],change=r['delta']-l['delta'],
                   tail_off=r['meanTPR0to1_off']-l['meanTPR0to1_off'],tail_on=r['meanTPR0to1_on']-l['meanTPR0to1_on'])

def collect(order,data,trunc):
    rr=[];hh=[]
    no_trunc=set().union(*trunc.values())
    common=set(data['source_raw']) & set(data['source_clean'])
    for view,ds in data.items():
        if not ds:continue
        panels=['paired']
        if view=='flat_h1':panels+=['untruncated']
        if common and not view.startswith('source'):panels+=['same_humans']
        for group in panels:
            skip=no_trunc if group=='untruncated' else set()
            ca,he=[[k for k in order[m] if k in ds and k not in skip and
                    (group!='same_humans' or k in common)] for m in ['calibration','human_test']]
            hd=np.array([order['human_domains'][k] for k in he])
            names=sorted(ds[ca[0]])
            c,h=[np.array([[ds[k][d] for d in names] for k in keys]) for keys in [ca,he]]
            for j,d in enumerate(names):
                hh.extend(human_rows('SE',view,group,d,c[:,j],h[:,j],hd))
            for run in RUNS:
                if view.startswith('source') and run.endswith('-2'):continue
                pairs=[[iid(run,q,m) for m in MODES] for q in order[run[0]]]
                complete=[z for z in pairs if all(k in ds and k not in skip for k in z)]
                use=[n for n in names if not view.startswith('source') or n[-1] in ('L',run[0])]
                x=np.array([[[ds[k][d] for d in use] for k in z] for z in complete])
                info=dict(source='SE',view=view,run=run,window='W150',panel=group,requests=len(pairs))
                for j,d in enumerate(use):
                    i=names.index(d)
                    rr.extend(rates(info,d,c[:,i],h[:,i],x[:,:,j]))
    table(R/'human_fpr.csv',hh)
    table(R/'detector_rates.csv',rr)
    table(R/'A_minus_L.csv',list(alignment(rr)))

def moments_summary(order,data,aux):
    rows=[]
    def emit(view,run,name,measure,keys,pairs):
        if not pairs:
            rows.append(dict(view=view,run=run,term=name,contrast=measure,eligible=len(keys),n=0))
            return
        a,b=np.array(pairs).T
        rows.append(dict(view=view,run=run,term=name,contrast=measure,eligible=len(keys),n=len(b),
                         mean_ref=a.mean(),mean_target=b.mean(),mean_diff=(b-a).mean(),
                         median_diff=np.median(b-a),lower_fraction=(b<a).mean()))
    for run in RUNS:
        g=run[0]
        for v in VIEWS[1:]:
            ds=data[v]
            if not ds or (v.startswith('source') and run.endswith('-2')):continue
            qs=[q for q in order[g] if all(iid(run,q,m) in ds for m in MODES)]
            for f in ('QLS' if v=='flat_h1' else g+'L'):
                for term in ('mean_u','mean_b','mean_u_minus_b','mean_H_base'):
                    a=[[aux[v,iid(run,q,m)].get(f,{}).get(term) for m in MODES] for q in qs]
                    emit(v,run,f+'_'+term,'ON-OFF',qs,[z for z in a if None not in z])
            if v=='source_raw':
                for m in MODES:
                    keys=[iid(run,q,m) for q in order[g] if iid(run,q,m) in ds]
                    for d in ds[keys[0]]:
                        emit(v,run,d,m+':raw-clean',keys,[(data['source_clean'][k][d],ds[k][d]) for k in keys])
    table(R/'raw_moments_summary.csv',rows)

def paired(order,data,available):
    """Column-aligned threshold and prompt bootstrap, also for the common human subset."""
    out=[]
    for gi,g in enumerate('QS'):
        views=[v for v in VIEWS if data[v]]
        setups=[('full_humans',views[:2],list('QLS'))]
        if 'source_raw' in views:
            setups.append(('same_humans',views,[g,'L']))
        for group,vs,fams in setups:
            cols=[(v,f'{a}_{f}') for v in vs for f in fams for a in ALGS]
            if group=='full_humans':cols+=[('flat_h1',d) for d in available]
            def vec(k):return [data[v][k][d] for v,d in cols]
            def human(role):
                ks=[k for k in order[role] if all(k in data[v] for v in vs)]
                return np.array([vec(k) for k in ks]),np.array([order['human_domains'][k] for k in ks])
            c,cd=human('calibration')
            h,hd=human('human_test')
            # Human draws use identical seeds for both generators. Only the calibration
            # set defines thresholds. Draw each shared panel once across all columns.
            cuts,fps=human_draws(c,h,cd,hd)
            arms=[g+'-natural-1',g+'-bridge-1']
            if group=='full_humans':arms.append(g+'-natural-2')
            for sample in ['four','six'] if group=='full_humans' else ['four']:
                runs=arms[:2] if sample=='four' else arms
                cand=order[g+('4' if sample=='four' else '6')]
                qs=[q for q in cand if all(iid(r,q,m) in data[v] for v in vs for r in runs for m in MODES)]
                x=np.array([[[vec(iid(r,q,m)) for m in MODES] for r in runs] for q in qs])
                dom=np.array([order['domains'][q] for q in qs])
                rng=np.random.default_rng([20261215,gi,301])
                chunks=[]
                for i in range(0,len(cuts),32):
                    k=cuts[i:i+32]
                    ii=idx(dom,len(k),rng,i==0)
                    chunks.append((x[ii]>k[:,None,None,None,:]).mean(1))
                rates=np.concatenate(chunks)
                info=dict(gen=g,panel=sample,humans=group,n=len(qs),cal=len(c),test=len(h),alpha=.01)
                def emit(view,d,a):
                    for j,r in enumerate(runs):
                        for metric,z in [('OFF',a[:,j,0]),('ON',a[:,j,1]),('delta',a[:,j,1]-a[:,j,0])]:
                            out.append(dict(**info,view=view,det=d,term=r+'_'+metric,**summary(z)))
                    delta=a[:,:,1]-a[:,:,0]
                    out.append(dict(**info,view=view,det=d,term='fixed_minus_natural1',**summary(delta[:,1]-delta[:,0])))
                    if len(runs)==3:
                        out.append(dict(**info,view=view,det=d,term='natural2_minus_natural1',**summary(delta[:,2]-delta[:,0])))
                for j,(v,d) in enumerate(cols):
                    a=rates[...,j]
                    emit(v,d,a)
                    if d.startswith('A_'):
                        emit(v,'A_minus_L_'+d[-1],a-rates[...,cols.index((v,'L_'+d[-1]))])
                    if v=='flat_h1' and d not in EXTRA:
                        emit('flat-legacy',d,a-rates[...,cols.index(('legacy_h1',d))])
                    if v.startswith('source'):
                        emit(v+'-legacy',d,a-rates[...,cols.index(('legacy_h1',d))])
                        if v=='source_raw':
                            emit('raw-clean',d,a-rates[...,cols.index(('source_clean',d))])
                print(g,group,sample,len(qs),flush=True)
    table(R/'representation_effects.csv',out)

def main():
    if sys.argv[1:] == ['history']:
        historical()
        order=get(P/'order.json')
        old=load_data()
        collect(order,dict(legacy_h1=old,source_raw={},source_clean={}),{})
        return
    log('I4_start')
    order=get(P/'order.json')
    data,aux,trunc=merged()
    names=[f for f in EXTRA if f in data['flat_h1'][order['calibration'][0]]]
    collect(order,data,trunc)
    moments_summary(order,data,aux)
    choose(data['flat_h1'],'flat_h1',NINE+names)
    paired(order,data,names)
    log('I4_stats_ok',available=names)
if __name__=='__main__':main()
