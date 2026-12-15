"""Do OFF detections lost on the first ON draw stay lost on the next one?"""
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import g_run as g
from audit import ALPHAS, REPORT
from common import RUN, table


def counts(x):
    off,a,b = x.T
    return dict(n=len(x),off_hits=int(off.sum()),lost_a=int((off & ~a).sum()),
                lost_b=int((off & ~b).sum()),lost_both=int((off & ~a & ~b).sum()),
                regained_both=int((~off & a & b).sum()),on_flips=int((a!=b).sum()))


def risk(x):
    # P(miss B | hit OFF, miss A) minus P(miss B | hit OFF, hit A).
    off,a,b = x.transpose(2,0,1)
    def miss(mask):
        num,den = (mask & ~b).sum(1),mask.sum(1)
        return np.divide(num,den,out=np.full(len(x),np.nan),where=den>0)
    return miss(off & ~a),miss(off & a)


def repeat(ds,det,w,values,labels,reps=5000):
    modes = ('OFF','ON100','ON100-B')
    ids = sorted(set.intersection(*(set(values[m]) for m in modes)))
    cids = sorted(values['calibration'])
    cal = np.array([values['calibration'][k] for k in cids])
    x = np.array([[values[m][k] for m in modes] for k in ids])
    # Same bootstrap indices across detectors with identical eligible sets.
    rng = np.random.default_rng(20261213)
    dist = []
    for start in range(0,reps,100):
        b = min(100,reps-start)
        i,j = [g.st.idx([labels[k] for k in keys],b,rng,False) for keys in (ids,cids)]
        cuts = np.quantile(cal[j],1-np.array(ALPHAS),axis=1)
        dist.append(np.stack([np.subtract(*risk(x[i]>cut[:,None,None])) for cut in cuts]))
    for alpha,z in zip(ALPHAS,np.concatenate(dist,axis=1)):
        hit = x > np.quantile(cal,1-alpha)
        a,b = risk(hit[None])
        valid = np.isfinite(z)
        lo,hi = np.quantile(z,[.025,.975]) if valid.all() else ('','')
        yield dict(dataset=ds,det=det,window=w,alpha=alpha,**counts(hit),
                   miss_after_loss=a[0],miss_after_hit=b[0],risk_difference=a[0]-b[0],
                   low=lo,high=hi,defined_boot=int(valid.sum()),reps=reps)


def run():
    cols = ['dataset','detector_ver','window','domain','qid','condition','score']
    t = pq.read_table(RUN/'audit/samples_p01.parquet',columns=cols,
                       filters=[('valid','=',True),('input_variant','=','clean'),('context','=','C0'),
                                ('condition','in',['OFF','ON100','ON100-B','calibration'])])
    labels, cells = {},defaultdict(lambda:defaultdict(dict))
    for ds,det,w,domain,q,m,s in zip(*(t[k].to_pylist() for k in cols)):
        labels[q] = domain
        cells[ds,det,w][m][q] = s
    table(REPORT/'repeat.csv',[r for key,v in sorted(cells.items()) for r in repeat(*key,v,labels)])


if __name__ == '__main__':
    run()
