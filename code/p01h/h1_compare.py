"""Supplementary same-prompt contrasts at fixed empirical 1% thresholds."""
import numpy as np
from audit import crossfit
from common import table
from h1 import PRIMARY,SOURCES,MODES,REPORT


def four_hits(hit,replicate):
    # question x run x mode x detector
    a,b = hit[:,0].astype(float),hit[:,1].astype(float)
    d1,d2 = a[:,1]-a[:,0],b[:,1]-b[:,0]
    effects = dict(delta_first=d1,delta_second=d2,second_minus_first=d2-d1)
    if replicate:
        effects.update(squared_mode_effect=d1*d2,flip_off=a[:,0]!=b[:,0],flip_on=a[:,1]!=b[:,1])
    return {k:v.mean(0) for k,v in effects.items()}


def compare(second,names,human,first_scores,second_scores,prompts):
    rates,folds = [],[]
    for source in SOURCES:
        keys = [(source,r['domain'],r['qid']) for r in prompts if r['source']==source]
        c,h = [np.array([v for k,v in human.items() if k[0]==source and k[-1]==role])
               for role in ('calibration','human_test')]
        cut = np.quantile(c,.99,axis=0)
        missing = np.full(len(names),-np.inf)
        x = np.array([[[s.get((*q,m),missing) for m in MODES] for s in
                       (first_scores,second_scores)] for q in keys])
        good = np.isfinite(x).all((1,2,3))
        for pool,keep in [('request_yield',np.ones(len(keys),bool)),('common_W150',good)]:
            if keep.any():
                for metric,values in four_hits(x[keep]>cut,second.endswith('-2')).items():
                    for det,value in zip(names,values):
                        rates.append(dict(source=source,first=PRIMARY if second=='S-natural-1' else second[0]+'-natural-1',
                                          second=second,pool=pool,n=int(keep.sum()),metric=metric,det=det,value=value))
        labels = np.array([k[1] for k in keys])[good]
        folds.append((x[good],c,h,(labels,None,None)))
    table(REPORT/f'{second}_matched.csv',rates)
    if second=='S-natural-1' and all(len(np.unique(l[0]))<len(x) for x,c,h,l in folds):
        # Only published LAPD and Fast variants enter the selector, no duplicate analytic arms.
        cols = [i for i,d in enumerate(names) if d.startswith(('lapd_', 'fast_'))]
        data = [(x[:,:,:,cols],c[:,cols],h[:,cols],l) for x,c,h,l in folds]
        table(REPORT/'selection.csv',list(crossfit(data,[names[i] for i in cols])))
