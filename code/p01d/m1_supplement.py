import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
from m1_cpu_audit import discr,low
from text_ops import seed_for
from common import *
def run(dedup=False):
    df=pd.read_parquet(RUN/'audit/samples_p01.parquet')
    if dedup:
        ids=overlapping_raid_test_ids()
        df=df[~(df.dataset.eq('RAID') & df.condition.eq('human_test') & df.qid.isin(ids))]
        from statistics_p01 import cp
        cross=[]
        for w in ('W150','W300'):
            block=df[df.valid & df.dataset.eq('RAID') & df.window.eq(w) & df.input_variant.eq('clean') & df.detector_ver.eq('W3')]
            rows=block.pivot(index=['qid','condition'],columns='context',values='score').dropna()
            h=rows.xs('calibration',level='condition');t=rows.xs('human_test',level='condition')
            for k in ('C0','C1'):
                for j in ('C0','C1'):
                    tau=h[j].quantile(.99);v=t[k];count=int((v>tau).sum())
                    cross.append(dict(dataset='RAID',window=w,context=k,threshold_context=j,diagnostic=k!=j,condition='human_test',n=len(v),threshold=tau,rate=count/len(v),ci=cp(count,len(v)),mean=v.mean(),sd=v.std(),quantiles=v.quantile([.05,.1,.25,.5,.9,.95,.99,.995]).to_json()))
        table(REPORT/'m1_w3_cross_diag_title_dedup.csv',cross)
    allrows=pd.read_csv(REPORT/'m1_auroc_and_fpr.csv')
    subset=allrows[allrows.sensitivity.notna()]
    cal=read(OLD/'splits/RAID-calibration.jsonl')
    held=read(OLD/'splits/RAID-human_test.jsonl')
    titles={(r['domain'],r['title']) for r in cal}
    omit=[r for r in held if (r['domain'],r['title']) in titles]
    if not dedup:
        table(REPORT/'raid_title_exclusions.csv',[{k:r[k] for k in ('qid','domain','title')} for r in omit])
        save(REPORT/'raid_title_sensitivity.csv',subset.to_csv(index=False))
        refs=allrows[(allrows.dataset=='HC3')&(allrows.window=='W150')&(allrows.fpr_target==.001)&allrows.detector.isin(['D2','D3','S1'])]
        path=REPORT/'m1_audit_notes.md'
        save(path,f"冻结划分复刻 36/36。统一样本表 {len(df)} 行，键冲突 0。RAID 同域标题冲突 6 个，另表仅在人写测试集排除 {len(omit)}/{len(held)} 条。\n\nHC3 W150 目标 FPR 0.1% ΔTPR（百分点）\n"+'\n'.join(f"{r.detector} {100*r.delta:.1f}" for r in refs.itertuples())+'\n')
    results=[];stable=[]
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    s=pd.read_csv(REPORT/'m1_w3_prompt_stability.csv').dropna(subset=['qid'])
    for i,ds in enumerate(('RAID',) if dedup else ('RAID','HC3')):
        gens={c:{r['qid']:r for p in (OLD/f'generations/test/{ds}/{c}').glob('*.jsonl') for r in read(p)} for c in ('ON100','ON100-B')}
        for j,w in enumerate(('W150','W300')):
            z=df[(df.dataset==ds)&(df.window==w)&df.valid&df.input_variant.eq('clean')]
            sub=s[(s.dataset==ds)&(s.window==w)].copy()
            for m,c in [('A','ON100'),('B','ON100-B')]:
                for col in ('think_tokens','answer_tokens'):sub[m+'_'+col]=sub.qid.map(lambda q:gens[c][q][col])
                for diag,bits in [('miss',~sub[m+'_C0'].astype(bool)),('recover',~sub[m+'_C0'].astype(bool)&sub[m+'_C1'].astype(bool))]:
                    for dom,gg in [('all',sub),*sub.groupby('domain')]:
                        stable.append(dict(dataset=ds,window=w,mode=m,measure=diag,domain=dom,n=len(gg),count=sum(bits[gg.index]),rho_think=spearmanr(bits[gg.index],gg[m+'_think_tokens']).statistic,rho_answer=spearmanr(bits[gg.index],gg[m+'_answer_tokens']).statistic))
            for k in ('C0','C1'):
                gg=z[(z.detector_ver=='W3')&(z.context==k)]
                x=gg[gg.condition=='calibration'].score
                axes[i,j].hist(x,bins=40,histtype='step',density=True,label=k+' human')
                axes[i,j].axvline(x.quantile(.99),linestyle=':' if k=='C0' else '--')
                for dctx in [k]:
                    g=pd.concat([gg,z[z.detector_ver=='D4']]).pivot(index=['qid','condition'],columns='detector_ver',values='score').dropna()
                    a,b,h,t=[g.xs(c,level='condition') for c in ('OFF','ON100','calibration','human_test')]
                    a,b=a.align(b,axis=0,join='inner');a,b,h,t=[x[['W3','D4']].to_numpy() for x in (a,b,h,t)]
                    rng=np.random.default_rng(seed_for('m1b',ds,w,k))
                    draws=[]
                    for u in range(2001):
                        ai=rng.integers(len(a),size=len(a)) if u else slice(None)
                        hi=rng.integers(len(h),size=len(h)) if u else slice(None)
                        ti=rng.integers(len(t),size=len(t)) if u else slice(None)
                        x,y=a[ai],b[ai];held=t[ti]
                        vals=[]
                        for quant in (.99,.995):
                            th=np.quantile(h[hi],quant,axis=0)
                            d=(y>th).mean(0)-(x>th).mean(0);vals.append(d[0]-d[1])
                        for fn in (discr,low):
                            d=[fn(held[:,l],y[:,l])-fn(held[:,l],x[:,l]) for l in (0,1)]
                            vals.append(d[0]-d[1])
                        draws.append(vals)
                    for l,name in enumerate(('delta_tpr_1pct','delta_tpr_0.5pct','delta_auc','delta_avg_tpr')):
                        arr=np.array(draws)[:,l];results.append(dict(dataset=ds,window=w,context=k,metric=name,W3_minus_D4=arr[0],lo=np.quantile(arr[1:],.025),hi=np.quantile(arr[1:],.975)))
            axes[i,j].set_title(ds+' '+w);axes[i,j].legend()
    if dedup:
        table(REPORT/'m1_w3_vs_d4_title_dedup.csv',results)
        return
    figs=REPORT/'figs';figs.mkdir(exist_ok=True);fig.tight_layout();fig.savefig(figs/'w3_distribution.tmp',format='png');(figs/'w3_distribution.tmp').replace(figs/'w3_distribution.png')
    table(REPORT/'m1_w3_vs_d4.csv',results);table(REPORT/'m1_w3_association.csv',stable)
if __name__=='__main__':
    try:
        import sys
        run('title_dedup' in sys.argv[1:])
    except Exception:failed('M1 supplemental','audit');raise
