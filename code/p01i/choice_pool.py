"""Post-hoc paired selector. HOLDOUT = natural-2 only, shared calibration and question indices."""
import sys
from collections import Counter
from base_i import *
from g_stats import idx
from h1_prompt_check import split

RULES=['fixed_OFF','fixed_ON','natural1_OFF','natural1_ON']
REPS=5000

def index_draws(domains,seed,orig_split=False):
    rng=np.random.default_rng(seed)
    if orig_split:split(domains,rng)
    for start in range(0,REPS+1,64):
        yield idx(domains,min(64,REPS+1-start),rng,start==0)

def human_draws(c,h,cd,hd):
    cdraw=index_draws(cd,[20261214,0])
    hdraw=index_draws(hd,[20261215,201])
    cuts=[]; fps=[]
    for ci,hi in zip(cdraw,hdraw):
        cut=np.quantile(c[ci],.99,axis=1,method='linear')
        cuts.append(cut)
        fps.append((h[hi]>cut[:,None,:]).mean(1))
    return np.concatenate(cuts),np.concatenate(fps)

def select(hits,held_fold,sizes,pools):
    # hits: draw x question x run x mode x candidate
    b,n,_,_,d=hits.shape
    y=np.zeros((b,len(pools),4,2))
    w=np.zeros((b,len(pools),4,d))
    fw=np.zeros((b,len(pools),2,4,d))
    for test in (0,1):
        held=held_fold==test
        assert (held.sum(1)==sizes[test]).all()
        rates=(hits*(~held)[:,:,None,None,None]).sum(1)/sizes[1-test]
        train=np.concatenate([rates[:,2],rates[:,0]],axis=1)
        total=(hits[:,:,1]*held[:,:,None,None]).sum(1)
        for i,cols in enumerate(pools):
            values=train[:,:,cols]
            best=values==values.max(2,keepdims=True)
            weights=np.zeros((b,4,d))
            weights[:,:,cols]=best/best.sum(2,keepdims=True)
            fw[:,i,test]=weights
            y[:,i]+=weights@total.transpose(0,2,1)/n
            w[:,i]+=weights*sizes[test]/n
    assert np.allclose(w.sum(-1),1)
    return y,w,fw

def draw(x,domains,fold,cuts,gi,pools,full_domains):
    rng=np.random.default_rng([20261214,gi,99])
    split(full_domains,rng) # consume the original split draws even on a reduced panel
    strata=[f'{d}/{f}' for d,f in zip(domains,fold)]
    sizes=np.bincount(fold)
    yy=[];ww=[];first=None
    for start in range(0,len(cuts),64):
        cut=cuts[start:start+64]
        ii=idx(strata,len(cut),rng,start==0)
        hits=x[ii]>cut[:,None,None,None,:]
        y,w,fw=select(hits,fold[ii],sizes,pools)
        yy.append(y);ww.append(w)
        if first is None:first=fw[0]
    return np.concatenate(yy),np.concatenate(ww),first

def split_draws(x,domains,gi,c,h,pools):
    folds=np.stack([split(domains,np.random.default_rng([20261214,gi,99]+([seed] if seed else [])))
                    for seed in range(101)])
    sizes=np.bincount(folds[0])
    for a in ALPHA:
        cut=np.quantile(c,1-a,axis=0)
        hit=x>cut
        y,w,_=select(np.broadcast_to(hit,(101,*hit.shape)),folds,sizes,pools)
        yield a,y,w,(h>cut).mean(0)

def load_data():
    return {r['key']:r['scores'] for r in lines(P/'legacy.jsonl')}

def arrays(order,data,g,names):
    runs=[r for r in RUNS if r[0]==g]
    def vec(k):return [data[k][a] for a in names]
    return np.array([[[vec(iid(r,q,m)) for m in MODES] for r in runs] for q in order[g+'6']])

def pack(z):
    return dict(original=z[0],minimum=z.min(),median=np.median(z),maximum=z.max())

def metrics(y):
    a,b=y[...,0],y[...,1]
    return dict(OFF=a,ON=b,increment=b-a)

def weights(names,x):
    return dump({n:float(v) for n,v in zip(names,x) if v!=0})

def outputs(gen,names,labels,y,w,fw,fp,view,n):
    rows=[]; contrasts=[]
    for pi,pool in enumerate(labels):
        for ri,rule in enumerate(RULES):
            info=dict(gen=gen,n=n,view=view,alpha=.01,pool=pool,rule=rule)
            z=y[:,pi,ri]
            gap=z-y[:,pi,0]
            fpr=(w[:,pi,ri]*fp).sum(-1)
            d=dict(**info,weights=weights(names,w[0,pi,ri]),boot_weights=weights(names,w[1:,pi,ri].mean(0)),
                   fold0=weights(names,fw[pi,0,ri]),fold1=weights(names,fw[pi,1,ri]))
            for k,a in dict(**metrics(z),fpr=fpr,**{'gap_'+m:u for m,u in metrics(gap).items()}).items():
                d[k],d[k+'_lo'],d[k+'_hi']=summary(a).values()
                d[k+'_pp']=100*a[0]
            rows.append(d)
            for j in range(pi):
                other=y[:,j,ri]
                for target,arr in [('pool_uplift',z-other),('gap_change',gap-(other-y[:,j,0]))]:
                    for k,v in metrics(arr).items():
                        contrasts.append(dict(**info,reference=labels[j],target=target,metric=k,
                                              **summary(v),point_pp=v[0]*100))
    return rows,contrasts

def validate_legacy(g,n,y,w,sens):
    check=[]
    for r in csvs(H1/'report/posthoc_choice.csv'):
        if r['gen']!=g:continue
        j=RULES.index(r['rule'])
        z=metrics(y[:,0,j]-y[:,0,0])[r['gain_vs_fixed_off'].replace('ON_minus_OFF','increment')]
        assert int(r['n'])==n
        actual=dict(natural2_off=y[0,0,j,0],natural2_on=y[0,0,j,1],**summary(z),
                    **dict(zip(OLD,w[0,0,j])),boot_fast_S=w[:,0,j,5][1:].mean())
        check.append(max(abs(float(r[k])-v) for k,v in actual.items()))
    assert len(check)==12 and max(check)<=1e-12,check
    old=[]
    for r in csvs(H1/'report/posthoc_splits.csv'):
        if r['gen']!=g:continue
        cur,=[a for a in sens if a['alpha']==float(r['alpha']) and a['pool']=='six' and
              a['rule']=='natural1_OFF' and a['metric']=='gap_ON']
        assert int(r['n'])==n and int(r['splits'])==101
        old.append(max(abs(cur[k]-float(r[k])) for k in ['original','minimum','median','maximum']))
    assert len(old)==4 and max(old)<=1e-12,old
    return dict(choice_rows=len(check),choice_max_error=max(check),split_rows=len(old),split_max_error=max(old))

def run(data,view,names):
    order=get(P/'order.json')
    labels=['six','nine']+([f'expanded{len(names)}'] if len(names)>9 else [])
    pools=[list(range(m)) for m in [6,9]+([len(names)] if len(names)>9 else [])]
    legacy=view=='legacy_h1'
    def humans(role):return np.array([[data[k][a] for a in names] for k in order[role]])
    def lab(role):return np.array([order['human_domains'][k] for k in order[role]])
    c,h=humans('calibration'),humans('human_test')
    assert np.isfinite(c).all() and np.isfinite(h).all()
    cuts,fp=human_draws(c,h,lab('calibration'),lab('human_test'))
    assert np.array_equal(np.quantile(c[:,:6],.99,axis=0),cuts[0,:6])
    assert np.array_equal((h[:,:6]>cuts[0,:6]).mean(0),fp[0,:6])
    audit=dict(status='post-hoc',names=names,calibration_seed=[20261214,0],held_seed=[20261215,201],
               cut=dict(zip(names,cuts[0])),held_fp=dict(zip(names,(h>cuts[0]).sum(0).tolist())),
               held_n=len(h),cal_n=len(c),source=sha(R/'samples.json'),code=sha(Path(__file__)),
               bootstrap=REPS,original_split='[20261214, gi, 99]',batch=64)
    result=[];diff=[];sens=[];minor=[]
    for gi,g in enumerate('QS'):
        x=arrays(order,data,g,names)
        assert np.isfinite(x).all() and len(x)==[1971,1857][gi]
        dom=np.array([order['domains'][q] for q in order[g+'6']])
        fold=np.array([order[g+'fold'][q] for q in order[g+'6']])
        assert np.array_equal(split(dom,np.random.default_rng([20261214,gi,99])),fold)
        assert not set(np.array(order[g+'6'])[fold==1]) & set(np.array(order[g+'6'])[fold==0])
        print(view,g,len(x),'decision',flush=True)
        y,w,fw=draw(x,dom,fold,cuts,gi,pools,dom)
        assert not w[:,0,:,6:].any() and not w[:,1,:,9:].any()
        np.savez(P/f'{view}_{g}_decision.npz',y=y,w=w,fw=fw,fp=fp,cuts=cuts,names=names)
        if legacy:
            sub=[]
            for a,sy,sw,_ in split_draws(x,dom,gi,c,h,pools):
                if a==.01:assert np.allclose(sy[0],y[0],atol=1e-12,rtol=0)
                for pi,pool in enumerate(labels):
                    for j,rule in enumerate(RULES):
                        gap=sy[:,pi,j]-sy[:,pi,0]
                        for term,z in [('',sy[:,pi,j]),('gap_',gap),('pool_uplift_',sy[:,pi,j]-sy[:,0,j]),
                                       ('gap_change_',gap-(sy[:,0,j]-sy[:,0,0]))]:
                            for k,v in metrics(z).items():
                                sub.append(dict(gen=g,alpha=a,pool=pool,rule=rule,metric=term+k,
                                    **pack(v),split_weights=weights(names,sw[:,pi,j].mean(0)),splits=101))
                np.savez(P/f'splits_{g}_{a}.npz',y=sy,w=sw)
            audit[g]=dict(**validate_legacy(g,len(x),y,w,sub),n=len(x),fold_sizes=np.bincount(fold).tolist(),
                          domains=dict(Counter(dom)),id_sha=digest(order[g+'6']))
            sens.extend(sub)
        else:
            old=np.load(P/f'legacy_h1_{g}_decision.npz')
            for pi in range(2):
                for j,r in enumerate(RULES):
                    z=y[:,pi,j]-old['y'][:,pi,j]
                    for target,arr in [('view_uplift',z),('view_gap_change',z-y[:,pi,0]+old['y'][:,pi,0])]:
                        for k,v in metrics(arr).items():
                            diff.append(dict(gen=g,n=len(x),view=view,alpha=.01,pool=labels[pi],rule=r,
                                reference='legacy_h1',target=target,metric=k,**summary(v),point_pp=v[0]*100))
            for a in ALPHA:
                cut=np.quantile(c,1-a,axis=0)
                sy,sw,_=select((x>cut)[None],fold[None],np.bincount(fold),pools)
                for pi,pool in enumerate(labels):
                    for j,r in enumerate(RULES):
                        minor.append(dict(gen=g,alpha=a,pool=pool,rule=r,off=sy[0,pi,j,0],on=sy[0,pi,j,1],
                            gap_on=sy[0,pi,j,1]-sy[0,pi,0,1],fpr=sw[0,pi,j]@(h>cut).mean(0),
                            weights=weights(names,sw[0,pi,j])))
        rows,between=outputs(g,names,labels,y,w,fw,fp,view,len(x))
        result.extend(rows);diff.extend(between)
    stem='choice_pool' if legacy else 'expanded_choice'
    table(R/(stem+'.csv'),result)
    table(R/(stem+'_contrasts.csv'),diff)
    if legacy:
        table(R/'choice_pool_split_sensitivity.csv',sens)
        audit['outputs']={a.name:sha(a) for a in R.glob('choice_pool*.csv')}
        put(R/'choice_pool_audit.json',audit)
        md=['# I1 · 事后选型复算','', '评价为另一折 natural-2。数值为百分比，最后一列为百分点。','',
            '|生成器|池|规则|OFF|ON|实测 FPR|ON 相对固定 OFF|','|---|---|---|---:|---:|---:|---:|']
        for r in result:
            md.append('|{gen}|{pool}|{rule}|{OFF_pp:.2f}|{ON_pp:.2f}|{fpr_pp:.2f}|{gap_ON_pp:+.2f}|'.format(**r))
        md+=['','|生成器|九池减六池 fixed_OFF 的 ON 提升|natural1_OFF 的 ON 规则差变化|','|---|---:|---:|']
        for g in 'QS':
            a,b=[next(v for v in diff if v['gen']==g and v['target']==k and v['metric']=='ON' and v['rule']==rule)
                 for k,rule in [('pool_uplift','fixed_OFF'),('gap_change','natural1_OFF')]]
            md.append(f"|{g}|{a['point_pp']:+.2f}|{b['point_pp']:+.2f}|")
        save(R/'choice_pool_readout.md','\n'.join(md)+'\n')
    else:table(R/'expanded_choice_workpoints.csv',minor)
if __name__=='__main__':
    log('I1_start')
    run(load_data(),'legacy_h1',NINE)
    log('I1_ok')
