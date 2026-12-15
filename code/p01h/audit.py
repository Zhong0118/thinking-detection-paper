"""Paired operating points, ROC tails and out-of-fold selection on existing scores."""
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import g_run as g
from common import ROOT, overlapping_raid_test_ids, table
from joint import roc_values

REPORT = Path(os.environ['H'])/'report'
ALPHAS = (.005,.01,.02,.05)
G_ROOT = ROOT/'runs/P01g_A_v1/G_20261212T035659Z'
G_SIG = '4452716d506a145e5c43a1733526780b696c1bf706975242fb28b44f631caa47'


def panel(scope, ds, w, gen, names, x, c, h, domains):
    assert np.isfinite(x).all() and np.isfinite(c).all() and np.isfinite(h).all()
    for j, det in enumerate(names):
        a, human = x[:,:,j], h[:,j]
        for alpha in ALPHAS:
            cut = np.quantile(c[:,j], 1-alpha)
            for domain in ['ALL']+sorted(set(domains)):
                v = a if domain == 'ALL' else a[np.asarray(domains)==domain]
                off, on = (v > cut).T
                auc, tail = roc_values(human, v, np.arange(len(h))[None], np.arange(len(v))[None],alpha)
                yield dict(scope=scope,dataset=ds,window=w,gen=gen,det=det,alpha=alpha,domain=domain,
                           n=len(v),cal=len(c),held=len(h),fp=int((human>cut).sum()),fpr=(human>cut).mean(),
                           off=off.mean(),on=on.mean(),delta=on.mean()-off.mean(),
                           lost=int((off & ~on).sum()),gained=int((~off & on).sum()),
                           auc_off=auc[0,0],auc_on=auc[0,1],tail_off=tail[0,0],tail_on=tail[0,1])


def historical():
    path = ROOT/'runs/P01d/audit/samples_p01.parquet'
    cols = ['dataset','qid','domain','window','detector_ver','condition','score']
    t = pq.read_table(path,columns=cols,filters=[('input_variant','=','clean'),('valid','=',True),
                      ('context','in',['answer','C0']),('condition','in',['calibration','human_test',*g.MODES])])
    exclude = overlapping_raid_test_ids()
    cells, labels = defaultdict(dict), {}
    for ds,qid,domain,w,det,mode,score in zip(*(t[k].to_pylist() for k in cols)):
        if ds=='RAID' and mode=='human_test' and qid in exclude:
            continue
        scores = cells[ds,w,det,mode]
        assert qid not in scores
        scores[qid] = score
        labels[ds,qid] = domain
    for ds in g.DS:
        def keys(windows, modes):
            return sorted(set.intersection(*(set(s) for (d,w,_,m),s in cells.items()
                                             if d==ds and w in windows and m in modes)))
        for w in ('W150','W300','full'):
            names = sorted({det for d,k,det,_ in cells if d==ds and k==w})
            def values(ids,mode):
                return np.array([[cells[ds,w,det,mode][q] for det in names] for q in ids])
            for scope, windows in [('P01_native',[w]),('P01_same',['W150','W300','full'])]:
                ids = keys(windows,g.MODES)
                x = np.stack([values(ids,m) for m in g.MODES],axis=1)
                c,h = [values(keys(windows,[role]),role) for role in ('calibration','human_test')]
                yield from panel(scope,ds,w,'Q',names,x,c,h,[labels[ds,q] for q in ids])


def chooser(train):
    # One weight vector per strategy. No access to evaluation fold or human test.
    utility = np.vstack([train,train.min(axis=0)])
    winners = np.isclose(utility, utility.max(axis=1,keepdims=True),rtol=0,atol=1e-12)
    return winners / winners.sum(axis=1,keepdims=True)


def crossfit(data, names, repetitions=200):
    rng = np.random.default_rng(20261212)
    splits = []
    for _ in range(repetitions):
        folds = []
        for x,c,h,(labels,_,_) in data:
            mask = np.zeros(len(x),bool)
            for dom in np.unique(labels):
                ids = np.flatnonzero(np.asarray(labels)==dom)
                mask[rng.permutation(ids)[::2]] = True
            folds.append(mask)
        splits.append(folds)
    for alpha in ALPHAS:
        cuts = [np.quantile(c,1-alpha,axis=0) for x,c,h,l in data]
        fpr = np.mean([(d[2]>cut).mean(0) for d,cut in zip(data,cuts)],axis=0)
        hits = [(d[0]>cut).astype(float) for d,cut in zip(data,cuts)]
        for gen, mix in [('Q',[1,0]),('S',[0,1]),('QS',[.5,.5])]:
            scores = [np.einsum('ngmd,g->nmd',z,mix) for z in hits]
            reps, picks = [], []
            for masks in splits:
                rates = []
                for train in (True,False):
                    rates.append(np.mean([s[m==train].mean(0) for s,m in zip(scores,masks)],axis=0))
                # Swap the halves and average their rates. Each source has weight 1/2.
                weights = [chooser(r) for r in rates]
                reps.append(np.mean([weights[i] @ rates[1-i].T for i in (0,1)],axis=0))
                picks.append(np.mean(weights,axis=0))
            reps = np.asarray(reps)
            for k,method in enumerate(('OFF','ON','worst')):
                gain = reps[:,k,1] - reps[:,0,1]
                off,on = reps[:,k].mean(axis=0)
                weights = np.mean(picks,axis=0)[k]
                yield dict(alpha=alpha,gen=gen,selector=method,repetitions=repetitions,
                           off=off,on=on,fpr=weights@fpr,gain_on=gain.mean(),
                           split_p05=np.quantile(gain,.05),split_p95=np.quantile(gain,.95),
                           **dict(zip(names,weights)))


def run():
    work = G_ROOT/'private'
    rows = g.split(work)
    assert g.f.digest(g.f.read(work/'protocol.json')) == G_SIG
    records = []
    for scope,gens,pairs in [('Q_available','Q','QL'),('QS_common','QS','QLS')]:
        names = [alg+'_'+s for s in pairs for alg in ('lapd','fast')]
        data = [g.dataset(G_ROOT,rows,ds,gens,pairs,G_SIG) for ds in g.DS]
        for ds,(x,c,h,labels) in zip(g.DS,data):
            for j,gen in enumerate(gens):
                records.extend(panel(scope,ds,'W150',gen,names,x[:,j],c,h,labels[0]))
    table(REPORT/'g_rates.csv',records)
    table(REPORT/'selection.csv',list(crossfit(data,names)))
    table(REPORT/'p01_rates.csv',list(historical()))


if __name__ == '__main__':
    run()
