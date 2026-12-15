"""H1 W150 analyses. The primary estimate is computed only after both sources finish."""
import json
import sys

import numpy as np
from audit import panel
from common import table
from h1_compare import compare
from smol_audit import lines
from h1 import SOURCES,MODES,PRIMARY,RUNS,REPORT,WORK,tasks
from uncertainty import estimates

ALGS = ('lapd','fast','F','A','W','L')


def load_scores(run,families):
    values = {}
    for family in families:
        progress = json.loads((REPORT/f'{run}_{family}_scoring.json').read_text())
        assert progress['complete']
        records = {}
        for path in sorted((WORK/'scores'/family/run).glob('*.jsonl')):
            for r in lines(path):
                key = r['source'],r['domain'],r['qid'],r['mode']
                z = [r['moments'][k]['z'] for k in ('fast','align','weighted','lapd')]
                records[key] = [r['lapd'],r['fast'],*z]
        assert len(records)==progress['target']
        if values:
            assert records.keys()==values.keys()
        for key,v in records.items():
            values.setdefault(key,[]).extend(v)
    return values


def by_source(human,ai,source,prompts):
    def group(mode):
        return [(k[1],v) for k,v in human.items() if k[0]==source and k[-1]==mode]
    cal,held = [group(m) for m in ('calibration','human_test')]
    ids = [(source,r['domain'],r['qid']) for r in prompts if r['source']==source]
    pair = [q for q in ids if all((*q,m) in ai for m in MODES)]
    c,h = [np.array([v for d,v in a]) for a in (cal,held)]
    x = np.array([[ai[(*q,m)] for m in MODES] for q in pair])
    labels = ([q[1] for q in pair],[d for d,v in cal],[d for d,v in held])
    return ids,x,c,h,labels


def per_request(run,source,names,ai,ids,c):
    cut = np.quantile(c,.99,axis=0)
    for m in MODES:
        rows = [ai[(*q,m)] for q in ids if (*q,m) in ai]
        hits = (np.asarray(rows).reshape(-1,len(names))>cut).sum(0)
        for det,n in zip(names,hits):
            yield dict(run=run,source=source,mode=m,det=det,requests=len(ids),
                       eligible=len(rows),hits=n,detections_per_request=n/len(ids))


def contrasts(arr,names):
    cols = dict(zip(names,arr.T))
    for alg in ALGS:
        cols['G_'+alg] = cols[alg+'_Q']-cols[alg+'_L']
    cols['J'] = cols['G_fast']-cols['G_lapd']
    cols['weight_on_alignment'] = cols['G_L']-cols['G_A']
    cols['subtract_base'] = cols['G_A']-cols['G_F']
    cols['weight_on_fast'] = cols['G_W']-cols['G_F']
    cols['interaction'] = cols['weight_on_alignment']-cols['weight_on_fast']
    return cols


def intervals(run,names,pools):
    if set(pools)==set(SOURCES):
        pools['macro'] = {k:np.mean([s[k] for s in pools.values()],axis=0) for k in pools[SOURCES[0]]}
    for ds,pool in pools.items():
        for metric,a in pool.items():
            cols = contrasts(a,names) if metric.startswith('delta') else dict(zip(names,a.T))
            for term,z in cols.items():
                lo,hi = np.quantile(z[1:],[.025,.975])
                primary = (run,ds,metric,term)==(PRIMARY,'macro','delta_0.01','G_lapd')
                yield dict(run=run,source=ds,metric=metric,term=term,point=z[0],lo=lo,hi=hi,
                           reps=len(z)-1,primary=int(primary))


def analyze(run,families,reps=5000):
    names = [alg+'_'+s for s in families for alg in ALGS]
    prompts = tasks()
    short = run.endswith('-W100')
    human,ai = [load_scores(key,families) for key in ('human-W100' if short else 'human',run)]
    pools,rates,all_requests = {},[],[]
    for i,source in enumerate(SOURCES):
        ids,x,c,h,labels = by_source(human,ai,source,prompts)
        all_requests.extend(per_request(run,source,names,ai,ids,c))
        print(source,len(ids),len(x),len(c),len(h),flush=True)
        if len(x):
            rates.extend(panel(run,source,'W100' if short else 'W150',run[0],names,x,c,h,labels[0]))
            pools[source] = estimates(x,c,h,labels,[20261212,101,i],reps)
    table(REPORT/f'{run}_rates.csv',rates)
    table(REPORT/f'{run}_requests.csv',all_requests)
    table(REPORT/f'{run}_intervals.csv',list(intervals(run,names,pools)))
    if run in RUNS and run!=PRIMARY:
        first = PRIMARY if run=='S-natural-1' else run[0]+'-natural-1'
        compare(run,names,human,load_scores(first,families),ai,prompts)


if __name__=='__main__':
    arg = sys.argv[1]
    if arg=='primary':
        analyze(PRIMARY,'QL')
    elif arg in (PRIMARY+'-W100','S-natural-1-W100'):
        analyze(arg,'QL')
    else:
        assert arg in RUNS and arg!=PRIMARY
        analyze(arg,'QLS')
