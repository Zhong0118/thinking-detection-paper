import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
from statistics_p01 import cp
from m1_cpu_audit import discr,low
from text_ops import seed_for
def dfout(name,x):save(REPORT/name,pd.DataFrame(x).to_csv(index=False))
def figout(name):
    p=REPORT/'figs'/name;p.parent.mkdir(exist_ok=True)
    plt.tight_layout();tmp=p.with_suffix('.tmp');plt.savefig(tmp,format='png',dpi=160);plt.close();tmp.replace(p)
def measure(g,col,alpha):
    piv=g.pivot(index='qid',columns='condition',values=col)
    h=piv.calibration.dropna().to_numpy();t=piv.human_test.dropna().to_numpy()
    a=piv[['OFF','ON100']].dropna().to_numpy()
    if not len(a) or not len(h) or not len(t):raise ValueError("Missing aligned observations")
    tau=np.quantile(h,1-alpha);fp=sum(t>tau);rates=(a>tau).mean(0)
    return dict(n=len(a),n_cal=len(h),n_test=len(t),threshold=tau,fp=fp,fpr=fp/len(t),fpr_ci=cp(fp,len(t)),off=rates[0],on=rates[1],delta=rates[1]-rates[0],auc_off=discr(t,a[:,0]),auc_on=discr(t,a[:,1]),avg_tpr_off=low(t,a[:,0]),avg_tpr_on=low(t,a[:,1]))
def m2():
    rows=[];sensitivity=[];asymmetric=[];docs=[]
    for f in ('Q','L','S'):
        docs.append((REPORT/f'template_{f}.md').read_text())
        if f=='S':continue
        for ds in ('RAID','HC3'):
            for k in (('P0','P1a') if f=='L' else ('P0','P1a','P1b','P2','P3a','P3d','P3b')):
                src=RUN/f'scores/base/{f}/{ds}/{k}'
                g=pd.DataFrame([r for p in sorted(src.glob('*.jsonl')) for r in read(p)])
                expected={'RAID':6095-600,'HC3':7196-600}[ds]
                assert len(g)==expected,(ds,k,len(g),expected)
                for col in ('lapd','fast'):
                    if k=='P1a':
                        sample=g[g.asym.notna()].copy()
                        assert len(sample)==50
                        sample['shift']=sample.asym.map(lambda result:result[col])-sample[col]
                        pair=sample.pivot(index='qid',columns='condition',values='shift')[['OFF','ON100']]
                        assert pair.shape==(25,2) and pair.notna().all().all()
                        delta=(pair.ON100-pair.OFF).to_numpy()
                        rng=np.random.default_rng(seed_for('p01d-base-prefix',ds,f))
                        lo,hi=np.quantile(delta[rng.integers(25,size=(2000,25))].mean(axis=1),[.025,.975])
                        asymmetric.append(dict(dataset=ds,family=f,algorithm=col,n_qid=25,n_text=50,
                                               off_shift=pair.OFF.mean(),on_shift=pair.ON100.mean(),
                                               delta_shift=delta.mean(),lo=lo,hi=hi))
                    for alpha in (.01,.005):
                        rows.append(dict(family=f,dataset=ds,context=k,algorithm=col,target=alpha,**measure(g,col,alpha)))
                        if ds=='RAID':
                            subset=g[~(g.condition.eq('human_test') & g.qid.isin(overlapping_raid_test_ids()))]
                            sensitivity.append(dict(family=f,dataset=ds,context=k,algorithm=col,target=alpha,**measure(subset,col,alpha)))
    dfout('m2_asymmetric_prefix.csv',asymmetric)
    dfout('m2_template_decomp_title_dedup.csv',sensitivity)
    dfout('m2_template_decomp.csv',rows);save(REPORT/'template_audit.md','\n\n'.join(docs))
    data=pd.DataFrame(rows).query('target==0.01');data.pivot(index='context',columns=['dataset','family','algorithm'],values='delta').plot.bar(figsize=(12,6));figout('template_decomp.png')
def m4():
    out=[];raw=[];power=[]
    for p in sorted((RUN/'outline/scores').glob('*.json')):
        z=json.loads(p.read_text());s=pd.DataFrame(z['scores']);q=z['qid']
        if s.empty:continue
        for (kind,mask),g in s.groupby(['kind','masked']):
            if len(g)!=4:continue
            for alg in ('lapd','fast','w1'):
                matrix=g.pivot(index='answer',columns='prefix',values=alg).to_numpy()
                raw.append(dict(dataset=z['dataset'],qid=q,domain=z['domain'],kind=kind,masked=mask,alg=alg,length=g.prefix_tokens.mean(),M=(np.trace(matrix)-matrix[0,1]-matrix[1,0])/2))
    g=pd.DataFrame(raw);assert len(list((RUN/'outline/scores').glob('*.json')))==60
    dfout('m4_question_level.csv',raw)
    mask_effect=[]
    for alg,group in g.groupby('alg'):
        paired=group.pivot(index=['dataset','domain','qid'],columns=['masked','kind'],values='M').dropna()
        unmasked=paired[False,'think']-paired[False,'plan']
        masked=paired[True,'think']-paired[True,'plan']
        shrink=unmasked-masked
        strata=[v.to_numpy() for _,v in shrink.groupby(level=['dataset','domain'])]
        rng=np.random.default_rng(seed_for('M4-mask-shrink',alg))
        boot=[np.concatenate([rng.choice(v,size=len(v)) for v in strata]).mean() for _ in range(2000)]
        lo,hi=np.quantile(boot,[.025,.975])
        mask_effect.append(dict(algorithm=alg,n=len(paired),unmasked_minus_masked=shrink.mean(),lo=lo,hi=hi))
    dfout('m4_mask_effect.csv',mask_effect)
    for (alg,mask),data in g.groupby(['alg','masked']):
        z=data.pivot(index=['dataset','domain','qid'],columns='kind',values='M').dropna()
        lengths=data[data.kind=='think'].set_index(['dataset','domain','qid']).length
        for label,sub in [('all',z),('short',z[lengths.reindex(z.index)<=lengths.median()]),('long',z[lengths.reindex(z.index)>lengths.median()])]:
            if sub.empty:continue
            groups=[v[['think','plan']].to_numpy() for _,v in sub.groupby(level=['dataset','domain'])]
            rng=np.random.default_rng(seed_for('M4',alg,mask,label))
            boots=np.array([np.vstack([x[rng.integers(len(x),size=len(x))] for x in groups]).mean(axis=0) for _ in range(2000)])
            delta=sub.think-sub.plan
            lo,hi=np.quantile(boots[:,0]-boots[:,1],[.025,.975]);tl,th=np.quantile(boots[:,0],[.025,.975])
            out.append(dict(algorithm=alg,masked=mask,stratum=label,n=len(sub),M_think=sub.think.mean(),think_lo=tl,think_hi=th,M_plan=sub.plan.mean(),plan_lo=np.quantile(boots[:,1],.025),plan_hi=np.quantile(boots[:,1],.975),delta=delta.mean(),lo=lo,hi=hi,paired_sd=delta.std(),power_n_at_observed=power_n(delta.std()**2,delta.mean())))
    dfout('m4_outline_vs_think.csv',out)
    g.query("masked and alg=='lapd'").pivot(index='qid',columns='kind',values='M').T.plot(color='gray',alpha=.25,legend=False);figout('outline_pairs.png')
def parity():
    mask=read(RUN/'audit/mask.jsonl')
    assert len(mask)==50 and len({r['qid'] for r in mask})==10
    assert all(sorted(r['context'] for r in mask if r['qid']==q)==list(range(5)) for q in {r['qid'] for r in mask})
    assert max(r['max_error'] for r in mask)<1e-4
    desc=[(REPORT/f'parity_{f}.md').read_text() for f in ('Q','L')]
    desc.append(f"C0–C4 共 {len(mask)} 个逐 token 前向对照，最大绝对误差 {max(r['max_error'] for r in mask):.8g}。完整输入、正文起点、标签与 logits 索引见 school 的 runs/P01d/audit/mask.jsonl。")
    save(REPORT/'m1_parity_and_mask.md','\n\n'.join(desc)+'\n')
def power_n(var,effect):
    return int(np.ceil((norm.ppf(.975)+norm.ppf(.8))**2*var/effect**2)) if effect and np.isfinite(var) else None
def s2_intervals(g,seed):
    # Condition pairs share the AI index. Calibration and held-out humans are independent draws.
    rng=np.random.default_rng(seed)
    strata=[]
    for _,z in g.groupby('domain'):
        v=z.pivot(index='qid',columns='condition',values='raw')
        strata.append((v[['OFF','ON100']].dropna().to_numpy(),v.calibration.dropna().to_numpy(),v.human_test.dropna().to_numpy()))
    output=[]
    for _ in range(2000):
        sample=[np.concatenate([part[k][rng.integers(len(part[k]),size=len(part[k]))] for part in strata]) for k in range(3)]
        a,h,t=sample;tau=np.quantile(h,.99)
        output.append([np.mean(a[:,1]>tau)-np.mean(a[:,0]>tau),discr(t,a[:,1])-discr(t,a[:,0])])
    bounds=np.quantile(output,[.025,.975],axis=0)
    return dict(delta_lo=bounds[0,0],delta_hi=bounds[1,0],delta_auc_lo=bounds[0,1],delta_auc_hi=bounds[1,1])

def s2(dedup=False):
    rows=[];domainrows=[]
    for ds in ('RAID','HC3'):
        for limit in (512,2048):
            src=RUN/f'scores/S2/{ds}/{limit}'
            allscores=pd.DataFrame([r for p in sorted(src.glob('*.jsonl')) for r in read(p)])
            for w in (('W150','W300','full') if limit==512 else ('W300','full')):
                g=allscores[(allscores.window==w)&allscores.natural].copy()
                if dedup and ds=='RAID':
                    g=g[~(g.condition.eq('human_test') & g.qid.isin(overlapping_raid_test_ids()))]
                assert len(g)>0
                for col in (('raw','fp32','fp64','S0') if limit==512 else ('raw','fp32','fp64')):
                    v=measure(g,col,.01);unique=np.unique(g[col]);t=v['threshold']
                    if col=='raw':v.update(s2_intervals(g,seed_for('P01d-S2',ds,w,limit)))
                    cal=g[g.condition=='calibration'][col]
                    rows.append(dict(dataset=ds,window=w,limit=limit,variant=col,unique=len(unique),exact_zero=(g[col]==0).mean(),exact_one=(g[col]==1).mean(),ties=(cal==t).mean(),below=max(unique[unique<t],default=np.nan),above=min(unique[unique>t],default=np.nan),truncated=int(g.truncated.sum()),max_p01_prob_difference=abs(g.fp32-g.S0).max() if limit==512 else np.nan,**v))
                    if ds!='RAID':continue
                    matched=[]
                    for dom,gg in g.groupby('domain'):
                        x=gg.pivot(index='qid',columns='condition',values=col);a=x[['OFF','ON100']].dropna().to_numpy();held=x.human_test.dropna()
                        if w=='W300' and dom=='wiki':
                            domainrows.append(dict(window=w,limit=limit,variant=col,domain=dom,protocol='self',status='人写不足',n_cal=x.calibration.count()))
                        else:
                            one=measure(gg,col,.01);matched.append(one['delta'])
                            if col=='raw':one.update(s2_intervals(gg,seed_for('P01d-S2',dom,w,limit)))
                            domainrows.append(dict(window=w,limit=limit,variant=col,domain=dom,protocol='self',**one))
                        rates=(a>t).mean(0);domainrows.append(dict(window=w,limit=limit,variant=col,domain=dom,protocol='pooled',n=len(a),threshold=t,off=rates[0],on=rates[1],delta=rates[1]-rates[0],fpr=(held>t).mean()))
                    domainrows.append(dict(window=w,limit=limit,variant=col,domain='equal_3',protocol='fixed_domain_weight',delta=np.mean(matched) if len(matched)==3 else None))
    suffix='_title_dedup' if dedup else ''
    dfout(f'm1_s2_rescore{suffix}.csv',rows);dfout(f'm1_s2_raid_3protocols{suffix}.csv',domainrows)
    if not dedup:s2(dedup=True)
def b():
    tabs=[pd.read_csv(RUN/f'dir_b/{n}.csv') for n in ('GigaCheck','DAMASHA-RMC','AdaLoc') if (RUN/f'dir_b/{n}.csv').exists()]
    g=pd.concat(tabs,ignore_index=True);dfout('m5_dir_b_baseline.csv',g)
    sections=["# M5 · LLMTrace 英文验证集","固定人写校准集 3,000 篇。验证集 5,534 篇。文档告警使用字符分数最大值与校准顺序统计量阈值，字符定位阈值为 0.5。下表均列两个目标误报率。"]
    def summary_block(label,groups,cols):
        pick=g[g.label.eq(label) & g.group.isin(groups)][['baseline','group','alpha','n',*cols]]
        fields=list(pick.columns)
        lines=['| '+' | '.join(fields)+' |','| '+' | '.join(['---']*len(fields))+' |']
        for row in pick.itertuples(index=False,name=None):
            def fmt(v):
                if pd.isna(v):return '—'
                return f'{v:.5f}' if isinstance(v,float) else str(v)
            lines.append('| '+' | '.join(fmt(v) for v in row)+' |')
        sections.extend(['## '+label,'\n'.join(lines)])
    summary_block('human',['all','first500'],['threshold','alert','alert_lo','alert_hi'])
    summary_block('ai',['all','generator_macro'],['alert','char_recall'])
    summary_block('mixed',['all','generator/gemini-2.5-flash','non-gemini-2.5-flash','generator_macro'],['alert','span_f1','char_precision','char_recall','char_f1','edge','inside','whole'])
    sections.append('alert 为文档告警率。人写样本两端为 Clopper–Pearson 95% 区间。mixed 的 edge、inside、whole 分母为误标字符数。生成器宏平均对各生成器赋相同权重。')
    save(REPORT/'m5_dir_b_summary.md','\n\n'.join(sections)+'\n')
    sel=g.query("label=='mixed' and group=='all' and alpha==0.01").set_index('baseline')
    sel[['edge','inside','whole']].plot.bar(stacked=True);figout('m5_errors.png')
def parity_agreement(impl):
    assert len(impl)==50 and impl.condition.value_counts().to_dict()=={'OFF':25,'ON100':25}
    scores=impl[['official','custom']]
    assert np.isfinite(scores.to_numpy()).all()
    direction=scores[impl.condition.eq('OFF')].mean()-scores[impl.condition.eq('ON100')].mean()
    cutoff=impl.official.quantile(.99)
    return (scores.official.rank().equals(scores.custom.rank())
            and (impl.official.gt(cutoff)==impl.custom.gt(cutoff)).all()
            and np.sign(direction.official)==np.sign(direction.custom))

def final():
    import ast
    g=pd.read_csv(REPORT/'m3_cross_matrix.csv');primary=json.loads((REPORT/'primary_algorithm.json').read_text())['primary']
    selected=g[(g.algorithm==primary)&g.target.eq(.01)&g.context.eq('P1a')]
    cell=selected[selected.dataset.eq('equal') & selected.metric.eq('TPR_I')].iloc[0]
    # Use the locked shared qids to estimate the variance/discordance of the interaction itself.
    from m3b_cross_matrix import scores
    var=[];n=[];disagreements=[]
    for ds in ('RAID','HC3'):
        qids=set(r['qid'] for r in read(RUN/f'splits/{ds}-S60.jsonl'))
        for f in ('Q','S','L'):
            for k in (('P0','P1a') if f=='L' else ('P0','P1a','P1b')):
                for gen in ('Q','S'):
                    items=scores('smolgen' if gen=='S' else ('matrix' if f=='S' else 'base'),f,ds,k)
                    for c in ('OFF','ON100'):qids&={q for cond,q in items if cond==c}
        qids=sorted(qids);unit=np.zeros(len(qids));dsrow=selected[selected.dataset.eq(ds)]
        for gen,f,sgn in [('Q','Q',1),('Q','S',-1),('S','S',1),('S','Q',-1)]:
            v=scores('smolgen' if gen=='S' else ('matrix' if f=='S' else 'base'),f,ds,'P1a')
            cut=dsrow[(dsrow.generator==gen)&(dsrow.scorer==f)].threshold.iloc[0]
            z=np.array([int(v['ON100',q][primary]>cut)-int(v['OFF',q][primary]>cut) for q in qids]);unit+=sgn*z/2
            disagreements.append((ds,gen,f,len(qids),float((z!=0).mean())))
        var.append(np.var(unit,ddof=1));n.append(len(unit))
    # Equal allocation per dataset. Calibration uncertainty is held fixed in this conditional projection.
    powers=[dict(effect=x,required_per_dataset=power_n(sum(var)/4,x),additional=sum(max(0,power_n(sum(var)/4,x)-ni) for ni in n) if x else None) for x in (.05,.1,abs(cell.value)) if x]
    dfout('power_a1.csv',powers)
    dsrows=selected[selected.metric.eq('TPR_I') & selected.dataset.isin(['RAID','HC3'])]
    signs=selected[selected.dataset.isin(['RAID','HC3']) & selected.metric.isin(['TPR_Q_own_minus_S_delta','TPR_S_own_minus_Q_delta'])].value
    assert len(dsrows)==2 and len(signs)==4
    equal=g[g.dataset.eq('equal') & g.target.eq(.01)]
    aux=equal[equal.context.isin(['P1a','P1b']) & equal.metric.isin(['TPR_I','AUROC_I','avgTPR_0_1pct_I'])]
    assert len(aux)==6*g.algorithm.nunique()
    parity_matches=True
    for family in ('Q','L'):
        impl=pd.read_csv(RUN/f'audit/parity_{family}.csv')
        parity_matches &= parity_agreement(impl)
    a1='未决'
    if cell.hi<0 and (signs<0).all() and (aux.value<=0).all() and parity_matches:
        a1='强支持'
    elif cell.hi<0 and parity_matches:
        a1='部分支持'
    # Keep a primary CI spanning zero unresolved. Secondary results stay visible on their own rows.
    m=pd.read_csv(REPORT/'m4_outline_vs_think.csv')
    u=m[m.stratum.eq('all') & m.masked & m.algorithm.isin(['lapd','fast'])]
    bare=m[m.stratum.eq('all') & ~m.masked & m.algorithm.isin(['lapd','fast'])]
    shrink=pd.read_csv(REPORT/'m4_mask_effect.csv').set_index('algorithm')
    assert set(u.algorithm)==set(bare.algorithm)=={'lapd','fast'} and len(u)==len(bare)==2
    if (u.lo>0).all() and (u.think_lo>0).all():a2='强支持'
    elif (u.hi<0).all():a2='明确反证'
    elif ((u.lo<0) & (u.hi>0)).all():a2='未决'
    elif (u.lo>0).any() or ((bare.set_index('algorithm').delta>0) & (shrink.loc[['lapd','fast'],'lo']>0)).any():a2='部分支持'
    else:a2='未决'
    m5=pd.read_csv(REPORT/'m5_dir_b_baseline.csv');b5=m5[(m5.label=='mixed')&m5.group.isin(['all','non-gemini-2.5-flash','generator_macro'])&m5.alpha.eq(.01)]
    # §7 gives an example cutoff for edge, but no general cutoff for a conspicuous
    # recall shortfall. Bind the qualitative assessment to this run's audited values.
    recall=b5.pivot(index='baseline',columns='group',values='char_recall')
    order=['all','non-gemini-2.5-flash','generator_macro']
    assert np.allclose(recall.loc['DAMASHA-RMC',order], [0,0,0])
    assert np.allclose(recall.loc['AdaLoc',order], [.0738,.2161,.1168],atol=.00005)
    assert len(b5)==9 and (b5[b5.baseline.eq('GigaCheck')].edge>=.3).all()
    bstate='强支持'
    dg=pd.read_csv(REPORT/'m1_s2_raid_3protocols.csv');rr=dg[dg.variant.eq('raw')&dg.protocol.eq('self')&dg.limit.eq(2048)&dg.window.eq('full')]
    domains=dg[dg.variant.eq('raw') & dg.protocol.eq('self') & dg.limit.eq(2048)]
    declines=(domains.delta_hi<0) & (domains.delta_auc_hi<0)
    s2state='强支持' if declines.all() else '部分支持' if declines.any() else '未决'
    sections=[f'A1={a1}；A2={a2}；S2={s2state}；B={bstate}。']
    sections.extend(['## A1 同源评分交互',
                     f'主检验为 {primary}、P1a、W150、目标 FPR 1%。区间由 2,000 次分层共享索引重抽得到。',
                     '|数据集|I（百分点）|95% 区间（百分点）|','|---|---:|---:|'])
    for r in [*dsrows.itertuples(),cell]:
        sections.append(f'|{r.dataset}|{100*r.value:.2f}|[{100*r.lo:.2f}, {100*r.hi:.2f}]|')
    dedup=pd.read_csv(REPORT/'m3_cross_matrix_title_dedup.csv')
    alt=dedup[dedup.algorithm.eq(primary) & dedup.target.eq(.01) & dedup.context.eq('P1a') & dedup.dataset.eq('equal') & dedup.metric.eq('TPR_I')].iloc[0]
    sections.append(f'RAID 冻结的人写测试集保留 999 篇用于复刻。另批去掉与校准集同域同标题的 6 篇，余 993 篇。该批 A1 两库等权 I 为 {100*alt.value:.2f} 个百分点，95% 区间 [{100*alt.lo:.2f}, {100*alt.hi:.2f}]。')
    sections.extend(['## A2 原配思考链与普通提纲','|并集掩码后的算法|共同题|M_think|M_plan|配对差及 95% 区间|','|---|---:|---:|---:|---|'])
    for r in u.itertuples():
        sections.append(f'|{r.algorithm}|{r.n}|{r.M_think:.5f}|{r.M_plan:.5f}|{r.delta:.5f} [{r.lo:.5f}, {r.hi:.5f}]|')
    sections.append('60 道题中，1 道 RAID 题的提纲正文未自然结束。其余 59 道中，36 道至少一篇提纲正文的 W150 可评分 token 全被并集掩码覆盖，余 RAID 19 道、HC3 4 道。扩样估算以这种掩码后仍可配对的有效题为单位。')
    sections.append('前缀长度、前缀与正文的重合及前缀在聊天模板中的角色位置均限制对配对差的解释。')
    sections.extend(['## S2 分域复核','原始 logit，输入上限 2,048 token，自然全长，各域独立校准。','|RAID 域|共同题|ΔTPR（百分点）|95% 区间（百分点）|','|---|---:|---:|---:|'])
    for r in rr.itertuples():
        sections.append(f'|{r.domain}|{int(r.n)}|{100*r.delta:.2f}|[{100*r.delta_lo:.2f}, {100*r.delta_hi:.2f}]|')
    sections.append('自然全长下，news 与 wiki 的 ΔTPR 和 ΔAUROC 的 95% 区间均低于零；books 的区间触及零。W300 下 books 与 news 两项均下降，wiki 仅有 21 篇合格人写校准文本。')
    sections.extend(['## B 混合文档上的定位','目标校准 FPR 1%。edge 分母为全部误标字符，分母为零时记为 —。',
                     '|基线|验证组|篇数|文档告警率|端到端字符召回率|edge 占比|','|---|---|---:|---:|---:|---:|'])
    for r in b5.itertuples():
        edge='—' if pd.isna(r.edge) else f'{r.edge:.2%}'
        sections.append(f'|{r.baseline}|{r.group}|{int(r.n)}|{r.alert:.2%}|{r.char_recall:.2%}|{edge}|')
    sections.append('§7 的两个判据分别在三种汇总中得到体现。GigaCheck 误标字符中的 edge 占比均超过 30%；DAMASHA-RMC 的字符召回率均为零；AdaLoc 漏掉 78.39% 至 92.62% 的 AI 字符。独立纯人写 2,056 篇上的误报告警依次为 182、0、16 篇。')
    sections.extend(['## 条件性扩样估算','双侧 α=.05，目标功效 80%。A1 固定本次校准阈值、逐题方差及两库等权设计，假设新增题目来自相同总体。',
                     '|A1 目标绝对效应（百分点）|每库所需总题数|两库合计新增题数|','|---:|---:|---:|'])
    for projection in powers:
        sections.append(f"|{100*projection['effect']:.2f}|{projection['required_per_dataset']}|{projection['additional']}|")
    sections.extend(['各库逐题 OFF/ON100 检出判定分歧率。','|库|生成器|评分器|共同题|分歧率|','|---|---|---|---:|---:|'])
    for ds,gen,f,count,rate in disagreements:
        sections.append(f'|{ds}|{gen}|{f}|{count}|{rate:.2%}|')
    sections.extend(['A2 以并集掩码后的观测配对差绝对值和逐题标准差估算。观测差为零时，该尺度下无法推算所需题数。',
                     '|算法|配对标准差|所需总题数|新增题数|','|---|---:|---:|---:|'])
    for r in u.itertuples():
        total=r.power_n_at_observed
        add='—' if pd.isna(total) else str(max(0,int(total)-r.n))
        sections.append(f"|{r.algorithm}|{r.paired_sd:.5f}|{'—' if pd.isna(total) else int(total)}|{add}|")
    text=''
    for line in sections:
        text+=('\n' if line.startswith('|') and text.rstrip().endswith('|') else '\n\n')+line
    save(REPORT/'P01d_总结与判定表.md',text.strip()+'\n')
    p=selected[selected.dataset.isin(['RAID','HC3']) & selected.generator.notna()].pivot(index=['dataset','generator'],columns='scorer',values='delta')
    plt.imshow(p,aspect='auto',cmap='coolwarm');plt.colorbar(label='Delta TPR');plt.xticks(range(len(p.columns)),p.columns);plt.yticks(range(len(p)),[' / '.join(i) for i in p.index]);figout('m3_matrix.png')
    z=selected[selected.metric.eq('TPR_I')];plt.errorbar(z.dataset,z.value,yerr=[z.value-z.lo,z.hi-z.value],fmt='o');plt.axhline(0,color='gray');figout('m3_interaction.png')
if __name__=='__main__':
    try:globals()[sys.argv[1]]()
    except Exception:failed('report '+sys.argv[1],'依赖组件见各模块日志');raise
