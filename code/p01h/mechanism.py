"""Paired score-scale ablations and historical implementation diagnostics."""
import numpy as np
from scipy.stats import spearmanr
from audit import G_ROOT,G_SIG,REPORT
from common import table
import g_run as g

ALGS = ('fast','align','weighted','lapd')


def split_change(num,sd):
    # Symmetric decomposition of z1-z0 into numerator and inverse-scale changes.
    inv = 1/sd
    a = (num[:,1]-num[:,0])*inv.mean(1)
    b = (inv[:,1]-inv[:,0])*num.mean(1)
    return a,b


def summaries(v):
    # v: question x mode x scorer x algorithm x (numerator, SD, z)
    num,sd,z = np.moveaxis(v,-1,0)
    d = z[:,1]-z[:,0]
    n,s = split_change(num,sd)
    np.testing.assert_allclose(d,n+s,atol=1e-9)
    return dict(change=d,numerator=n,scale=s,down=(d<0)+.5*(d==0))


def effects(draws,scorers):
    for metric,y in draws.items():
        arrays = dict(zip(scorers,y.transpose(1,0,2)))
        arrays['Q_minus_L'] = arrays['Q']-arrays['L']
        for pair,a in arrays.items():
            f,u,w,l = a.T
            contrasts = dict(zip(ALGS,a.T))
            contrasts.update(lapd_minus_align=l-u, align_minus_fast=u-f,
                             weighted_minus_fast=w-f, interaction=(l-u)-(w-f))
            for term,z in contrasts.items():
                lo,hi = np.quantile(z[1:],[.025,.975])
                yield dict(metric=metric,scorer=pair,term=term,point=z[0],low=lo,high=hi)


def read_family(family):
    folder = REPORT.parent/'private'/('moments_'+family)
    records = [r for p in sorted(folder.glob('*.jsonl')) for r in g.lines(p)]
    result = {(r['qid'],r['gen'],r['mode']):r for r in records}
    assert len(result)==len(records)
    return result


def run(reps=5000):
    work = G_ROOT/'private'
    rows = g.split(work)
    scores = {s:read_family(s) for s in 'QLS'}
    output,check = [],[]
    for scope,gens,scorers in [('Q_available','Q','QL'),('QS_common','QS','QLS')]:
        for gen in gens:
            pools = []
            for i,ds in enumerate(g.DS):
                hist,c,_,labels = g.dataset(G_ROOT,rows,ds,gens,scorers,G_SIG)
                ids = [r['qid'] for r in rows if r['dataset']==ds and r['role']=='formal' and
                       all(g.read_body(work,r,k,m,G_SIG)['audit']['eligible'] for k in gens for m in g.MODES)]
                def values(q,m,s):
                    r = scores[s][q,gen,m]
                    return [[r[alg][k] for k in ('num','sd','z')] for alg in ALGS]
                v = np.array([[[values(q,m,s) for s in scorers] for m in g.MODES] for q in ids])
                assert len(ids)==len(hist)
                for j,s in enumerate(scorers):
                    for k,alg in enumerate(('lapd','fast')):
                        old = hist[:,gens.index(gen),:,2*j+k]
                        new = v[:,:,j,ALGS.index(alg),2]
                        err = np.abs(old-new)
                        cut = np.quantile(c[:,2*j+k],.99)
                        check.append(dict(scope=scope,gen=gen,dataset=ds,scorer=s,statistic=alg,
                                          texts=err.size,mae=err.mean(),max_err=err.max(),
                                          rho=spearmanr(old.ravel(),new.ravel()).statistic,
                                          flips_old_cut=int(((old>cut)!=(new>cut)).sum())))
                idx = g.st.idx(labels[0],reps+1,np.random.default_rng([20261212,i]),True)
                pools.append({k:a[idx].mean(1) for k,a in summaries(v).items()})
            macro = {k:np.mean([p[k] for p in pools],axis=0) for k in pools[0]}
            for ds,pool in zip([*g.DS,'macro'],[*pools,macro]):
                output.extend(dict(scope=scope,gen=gen,dataset=ds,draws=reps,**v) for v in effects(pool,scorers))
    table(REPORT/'mechanism.csv',output)
    table(REPORT/'implementation.csv',check)


if __name__ == '__main__':
    run()
