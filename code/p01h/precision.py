"""Translate observed G variability into planning scenarios, before scoring external texts."""
import csv
import numpy as np
import g_run as g
from audit import G_ROOT, G_SIG, REPORT
from common import table


def draw(labels,size,n,rng):
    labels = np.asarray(labels)
    groups = [np.flatnonzero(labels==k) for k in np.unique(labels)]
    stops = np.rint(np.cumsum([0]+list(map(len,groups)))*size/len(labels)).astype(int)
    return np.concatenate([rng.choice(ids,(n,width)) for ids,width in zip(groups,np.diff(stops))],axis=1)


def gap(x,cut):
    hit = (x > cut[:,None,None,:]).astype(float)
    return ((hit[:,:,1,0]-hit[:,:,0,0])-(hit[:,:,1,1]-hit[:,:,0,1])).mean(1)


def plan(reps=2000):
    work = G_ROOT/'private'
    assert g.f.digest(g.f.read(work/'protocol.json'))==G_SIG
    rows = g.split(work)
    counts = list(csv.DictReader((REPORT/'external_counts.csv').open()))
    for j,ds in enumerate(g.DS):
        x,c,_,(labels,cal,_) = g.dataset(G_ROOT,rows,ds,'Q','QL',G_SIG)
        x,c = x[:,0][:,:,[0,2]], c[:,[0,2]]
        assert x.shape==(len(labels),2,2)
        fixed = np.quantile(c,.99,axis=0)[None]
        for source in ('SE','arXiv'):
            total,humans = [sum(int(r[k]) for r in counts if r['source']==source) for k in ('prompt','calibration')]
            for n in (400,total//2,total):
                rng = np.random.default_rng([20261212,j,n])
                samples = []
                for start in range(0,reps,100):
                    m = min(100,reps-start)
                    y = x[draw(labels,n,m,rng)]
                    cut = np.quantile(c[draw(cal,humans,m,rng)],.99,axis=1)
                    samples.append(np.stack((gap(y,fixed),gap(y,cut),gap(x[None],cut))))
                for key,t in zip(('questions','joint','calibration'),np.concatenate(samples,axis=1)):
                    yield dict(proxy=ds,design=source,n=n,cal=humans,reps=reps,variation=key,
                               sd=t.std(ddof=1),span95=(np.quantile(t,.975)-np.quantile(t,.025)))


if __name__=='__main__':
    table(REPORT/'planning.csv',list(plan()))
