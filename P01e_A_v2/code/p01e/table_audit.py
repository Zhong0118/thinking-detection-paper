"""Recompute A diagnostics from frozen P01d tables without importing training code."""
import argparse
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',type=Path,required=True,help='frozen report folder, not repository root')
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
d=args.source
out=args.out
if d.resolve()==out.resolve() or d.resolve() in out.resolve().parents:
    raise SystemExit('Do not write into the P01d report')
if not __debug__:
    raise SystemExit('Do not disable validation with python -O')
out.mkdir(exist_ok=True,parents=True)
checks={s[1].lstrip('*'):s[0] for s in (line.split(None,1) for line in (d/'SHA256SUMS').read_text(encoding='utf8').splitlines() if line.strip())}
inputs=[]
def read(name):
    p=d/(name+'.csv')
    raw=p.read_bytes()
    lf=raw.replace(b'\r\n',b'\n')
    expected=checks[p.name]
    assert any(hashlib.sha256(b).hexdigest()==expected for b in (raw,lf,lf.replace(b'\n',b'\r\n'))),p
    inputs.append(dict(file=p.name,hash_type='sha256',source_hash=expected))
    return pd.read_csv(p)
def emit(name, rows):
    t=pd.DataFrame(rows)
    tmp=out/(name+'.tmp')
    t.to_csv(tmp,index=False,float_format='%.10g')
    tmp.replace(out/(name+'.csv'))
    return t

# Decompose I using each paired generator-scorer cell. Intervals are from M3b.
a=read('m3_cross_matrix')
outrows=[]
for (alg,ctx,alpha),tab in a.groupby(['algorithm','context','target']):
    for metric,off,on,scale in [('TPR','off','on',100),('AUROC','auc_off','auc_on',1),('avgTPR_0_1pct','avg_tpr_off','avg_tpr_on',100)]:
        by={}
        for ds in ['HC3','RAID']:
            g=tab.loc[(tab.dataset==ds)&tab.off.notna()].set_index(['generator','scorer'])
            delta=scale*(g[on]-g[off])
            by[ds]=np.array([delta.get((i,i),np.nan)-delta.get((i,j),np.nan)
                              for i,j in [('Q','S'),('S','Q'),('Q','L'),('S','L')]])
        by['equal']=(by['HC3']+by['RAID'])/2
        for ds,(q,s,ql,sl) in by.items():
            r=tab[(tab.metric==metric+'_I')&(tab.dataset==ds)].iloc[0]
            assert np.isclose((q+s)/2,scale*r.value)
            outrows.append(dict(dataset=ds,alg=alg,context=ctx,target=alpha,metric=metric,
                units='pp' if scale==100 else 'auc',Q_own_minus_S=q,S_own_minus_Q=s,
                I=(q+s)/2,source_lo=scale*r.lo,source_hi=scale*r.hi,Q_own_minus_L=ql,S_own_minus_L=sl))
emit('01_interaction',outrows)
b=read('m2_template_decomp')
m=b[(b.algorithm=='lapd')&(b.target==.01)]
emit('02_template',m[['dataset','family','n','context','fpr','off','on','delta','auc_off','auc_on','avg_tpr_off','avg_tpr_on']])
g=read('m1_w3_cross_diag')
emit('03_cross_threshold',g[g.condition.isin(['human_test','ON100','OFF'])].pivot(index=['dataset','window','context','threshold_context'],columns='condition',values='rate').reset_index().rename(columns={'human_test':'fpr'}))

# Independent draws under fixed margins, permutation within each domain.
w=read('m1_w3_prompt_stability').dropna(subset=['qid']).copy()
rows=[]
for (ds,win),group in w.groupby(['dataset','window']):
    tot=np.zeros(4,dtype=int)
    pmf=np.array([1.0])
    expected=0
    for _,v in group.groupby('domain'):
        assert v.qid.is_unique
        assert set(v.A_C0.astype(str))|set(v.B_C0.astype(str)) <= {'False','True'}
        left=v.A_C0.astype(str)=='False'
        right=v.B_C0.astype(str)=='False'
        n,x,y,k=len(v),int(left.sum()),int(right.sum()),int((left&right).sum())
        tot+=[n,x,y,k]
        expected+=x*y/n
        pmf=np.convolve(pmf,hypergeom.pmf(np.arange(min(x,y)+1),n,x,y))
    n,x,y,k=tot
    rows.append(dict(dataset=ds,window=win,n=n,A_miss=x,B_miss=y,both_miss=k,
         prob_Bmiss_if_Amiss=k/x,prob_Bmiss_if_Ahit=(y-k)/(n-x),expected_overlap_within_domain=expected,
         p_one_sided_exploratory=pmf[k:].sum()))
emit('04_repeat_misses',rows)

# Recover all think pairs without conditioning on success of the plan arm.
m4=read('m4_question_level')
summary=read('m4_outline_vs_think')
rows=[]
for alg,v in m4.groupby('alg'):
    Z=v.pivot(index=['dataset','domain','qid'],columns=['kind','masked'],values='M')
    for flag in [True,False]:
        paired=Z.loc[:,[('think',flag),('plan',flag)]].dropna()
        src=summary[(summary.algorithm==alg)&(summary.masked==flag)&(summary.stratum=='all')].iloc[0]
        assert len(paired)==src.n and np.isclose((paired['think',flag]-paired['plan',flag]).mean(),src.delta)
    t=Z['think'].reindex(columns=[False,True])
    assert len(t)==60 and t.notna().all().all()
    rng=np.random.default_rng(123)
    boot=np.zeros((10000,2))
    for _,h in t.groupby(level=['dataset','domain']):
        boot+=h.to_numpy()[rng.integers(len(h),size=(len(boot),len(h)))].sum(axis=1)/len(t)
    for label,vec in [('think_bare',[1,0]),('think_masked',[0,1]),('masked_minus_bare',[-1,1])]:
        lo,hi=np.quantile(boot@vec,[.025,.975])
        rows.append(dict(algorithm=alg,measure=label,n=len(t),mean=t.mean().to_numpy()@vec,lo=lo,hi=hi))
emit('05_think_only',rows)
emit('06_m4_coverage',m4.groupby(['dataset','kind','masked','alg']).size().reset_index(name='n'))
emit('11_old_overlap',read('m4_prefix_lengths_and_overlap'))

# A fixed detector across two calibrations. Pooled rows never inherit a domain AUROC.
r=read('m1_s2_raid_3protocols')
z=read('m1_s2_raid_3protocols_title_dedup')
s2=[]
for label,frame in [('original',r),('title_dedup',z)]:
    sel=frame.loc[(frame.variant=='raw')&(frame.protocol!='fixed_domain_weight')]
    keys=['domain','window','limit']
    u=sel[sel.protocol=='self'].set_index(keys)
    v=sel[sel.protocol=='pooled'].set_index(keys)
    t=u[['n_cal','n_test','auc_off','auc_on','delta_auc_lo','delta_auc_hi','delta_lo','delta_hi','status']].copy()
    for prefix,block in [('self_',u),('pool_',v)]:
        for col in ['n','threshold','off','on','delta','fpr']:
            t[prefix+col]=block[col]
    t['split']=label
    s2.append(t.reset_index())
emit('07_s2_calibration',pd.concat(s2))
extra=read('m1_s2_rescore')
emit('08_s2_precision',extra[['dataset','window','limit','variant','truncated','ties','n','fpr','off','on','delta','auc_off','auc_on']])
tail=read('m1_auroc_and_fpr')
emit('09_extreme_tail',tail[(tail.fpr_target==.001)&(tail.window=='W150')][['dataset','detector','context','common','delta','tail_n','held_fpr','held_ci','sensitivity','status']])

# Same-algorithm association, purely exploratory; binary calls from W3 and M4 token windows differ.
calls=w[w.window=='W150'].copy()
calls['miss']=2-calls.A_C0.astype(int)-calls.B_C0.astype(int)
paired=calls.merge(m4[(m4.kind=='think')&m4.masked&(m4.alg=='lapd')],on=['dataset','domain','qid'],validate='one_to_one')
rows=[]
for key,g in [('all',paired),*list(paired.groupby('dataset'))]:
    rho,p=spearmanr(g.M,g.miss)
    rows.append(dict(dataset=key,n=len(g),rho=rho,nominal_asymptotic_p=p))
emit('10_same_algorithm_association',rows)
# A smaller ON-OFF gap is not automatically evidence of better detection.
cols=['dataset','family','n','context','fpr','off','on','delta','auc_off','auc_on','avg_tpr_off','avg_tpr_on']
templates=m[m.family=='Q'][cols].copy()
for ds,sg in templates.groupby('dataset'):
    assert set(sg.context)=={'P0','P1a','P1b','P2','P3a','P3d','P3b'}
    p0=sg[sg.context=='P0'].iloc[0]
    for col in ('off','on','delta','fpr','avg_tpr_on'):
        templates.loc[sg.index,col+'_minus_P0_pp']=100*(sg[col]-p0[col])
emit('12_template_delta',templates)
assert len(outrows)==108
emit('inputs',inputs)
print('OK: checked',len(inputs),'source tables. Results in',out)
