"""P01f F1–F7. CPU only. No repository writes. All claims are exploratory."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

SETS = ('RAID', 'HC3')
CTX = ('P0', 'P1a')
ALGS = ('lapd', 'fast')
COHORTS = ('M2', 'M3', 'rest')
MODES = ('OFF', 'ON100')
TARGETS = (.01, .005)
METRICS = ('TPR_1pct', 'TPR_0.5pct', 'AUROC', 'avgTPR_0_1pct')
HELD = ('original', 'title_dedup')
SIZE = dict(RAID=(299, 59, 3897, 999), HC3=(300, 60, 4996, 1000))


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def unique(rows, **keys):
    items = [r for r in rows if all(r[k] == str(v) for k,v in keys.items())]
    need(len(items) == 1, ('ambiguous source', keys, len(items)))
    return items[0]


def load_data(src, ds):
    # P01e's input reader preserves file hashes and checks frozen cache contracts.
    split = {}
    for name in ('test', 'S60', 'calibration', 'human_test'):
        run = 'P01d' if name == 'S60' else 'P01'
        path = f'runs/{run}/splits/{ds}-{name}.jsonl'
        items = src.jsonl(path)
        split[name] = {r['qid']:r for r in items}
        need(len(items) == len(split[name]) > 0, ('split', ds, name))
        if name == 'S60':
            frozen = src.read('runs/P01d/report/frozen_prompts.md')
            need(f'{ds}-S60.jsonl {src.hashes[path]}' in frozen, 'S60 fingerprint mismatch')
    domain = {}
    for name in ('test','calibration','human_test'):
        need(domain.keys().isdisjoint(split[name]), 'split overlap')
        domain.update({q:r['domain'] for q,r in split[name].items()})
    eligible = set(split['S60'])
    need(len(eligible) == 60 and eligible <= split['test'].keys() and
         all(domain[q] == split['S60'][q]['domain'] for q in eligible), 'S60 mismatch')
    ledger = src.csv('m3_valid')
    sub = eligible.copy()
    exclusions = {}
    for f,g,mode in product('QLS','QS',MODES):
        for ctx in (CTX if f == 'L' else (*CTX,'P1b')):
            rec = unique(ledger, dataset=ds, context=ctx, generator=g, scorer=f, mode=mode)
            exc = set(json.loads(rec['excluded']))
            need(exc <= eligible and int(rec['n']) == len(eligible-exc), 'invalid M3 exclusions')
            sub -= exc
            if g == 'Q':
                exclusions[ctx,f,mode] = exc
    raw = {}
    for ctx,f in product(CTX,'QLS'):
        scope = 'matrix' if f == 'S' else 'base'
        path = src.base / f'runs/P01d/scores/{scope}/{f}/{ds}/{ctx}'
        cols = raw[ctx,f] = {name:{} for name in (*MODES,'calibration','human_test')}
        for p in sorted(path.glob('*.jsonl')):
            for row in src.jsonl(p.relative_to(src.base)):
                q,mode = row['qid'],row['condition']
                need(q in domain and domain[q] == row['domain'] and mode in cols and q not in cols[mode],
                     ('qid or duplicate',path))
                z = [float(row[a]) for a in ALGS]
                need(np.isfinite(z).all(), 'nonfinite score')
                cols[mode][q] = z
        for mode in ('calibration','human_test'):
            need(cols[mode].keys() == split[mode].keys(), ('human score IDs',ds,ctx,f))
        for mode in MODES:
            valid = set(cols[mode])
            need(valid <= (eligible if f=='S' else split['test'].keys()) and
                 valid & eligible == eligible-exclusions[ctx,f,mode], ('M3 ledger mismatch',ds,ctx,f))
    for mode in MODES:
        need(all(raw[k,f][mode].keys() == raw['P0','Q'][mode].keys() for k,f in product(CTX,'QL')),
             ('M2 ID mismatch',ds,mode))
    full = set.intersection(*(set(raw['P0','Q'][m]) for m in MODES))
    need(sub <= full, 'M3 not nested')
    cal,held = sorted(split['calibration']),sorted(split['human_test'])
    need((len(full),len(sub),len(cal),len(held)) == SIZE[ds], ('frozen denominators',ds))
    qids = sorted(sub) + sorted(full-sub)
    def key(r):
        return r['domain'],r['title']
    if ds == 'RAID':
        titles = {key(r) for r in split['calibration'].values()}
        remove = [q for q in held if key(split['human_test'][q]) in titles]
        need(len(remove) == len({key(split['human_test'][q]) for q in remove}) == 6, 'RAID title overlap')
    else:
        remove = []
    keep = np.array([i for i,q in enumerate(held) if q not in remove])
    data = {}
    for (ctx,f),cols in raw.items():
        ids = qids if f!='S' else sorted(sub)
        c = np.array([cols['calibration'][q] for q in cal])
        h = np.array([cols['human_test'][q] for q in held])
        x = np.array([[cols[m][q] for m in MODES] for q in ids])
        for j,a in enumerate(ALGS):
            data[ctx,f,a] = (c[:,j],h[:,j],x[:,:,j])
    labels = [np.array([domain[q] for q in seq]) for seq in (sorted(sub),sorted(full-sub),cal,held)]
    return data, labels, keep


def draw(labels, size, rng, original=False):
    strata = [np.flatnonzero(labels == t) for t in np.unique(labels)]
    z = np.concatenate([rng.choice(s, (size,len(s))) for s in strata],axis=1)
    if original:
        z[0] = np.arange(len(labels))
    return z


def roc_values(h, x, hi, xi, alpha=.01):
    """Exact tied ROC areas using bootstrap multiplicities rather than sorting every ROC.
    h: held humans. x: n x 2 AI. hi, xi: b x sample-size bootstrap indices.
    Returns b x 2 AUROC and mean TPR over [0,alpha] with ROC linear interpolation.
    """
    n = len(h)
    need(hi.shape[1]==n and 0<alpha<=1, 'invalid ROC support')
    order = np.argsort(h)
    left = np.searchsorted(h[order], x, 'left')
    right = np.searchsorted(h[order], x, 'right')
    b = len(hi)
    hist = np.bincount((hi + n*np.arange(b)[:,None]).ravel(), minlength=n*b).reshape(b,n)
    cum = np.concatenate([np.zeros((b,1),int), np.cumsum(hist[:,order],axis=1)],axis=1)
    row = np.arange(b)[:,None,None]
    le = cum[row,right[xi]]
    lt = cum[row,left[xi]]
    auc = ((le+lt)/(2*n)).mean(axis=1)
    # Contribution of one positive. For tied negatives the ramp has width equal
    # to the number of ties. Beyond the ramp, each additional negative counts fully.
    width = alpha*n
    u = np.clip(width - (n-le), 0, width)
    ties = le-lt
    area = np.maximum(u-ties,0) + .5*np.minimum(u,ties)**2 / np.maximum(ties,1)
    return auc, area.mean(axis=1)/width


def simulate(data, labels, keep, reps, seed, batch=64):
    # M3 and the disjoint complement are resampled separately, keeping M2 nested.
    # Each draw is reused for every context, scorer, algorithm and response mode.
    sub,rest,cal,held = labels
    rng = np.random.default_rng(seed)
    out = {}
    for start in range(0,reps+1,batch):
        size = min(batch,reps+1-start)
        def sample(lab):
            return draw(lab,size,rng,start==0)
        a,b,ci,hi = map(sample,labels)
        selected = {'M3':a,'rest':b+len(sub),'M2':np.c_[a,b+len(sub)]}
        test = {'original':(np.arange(len(held)),hi)}
        if len(keep) != len(held):
            test['title_dedup'] = (keep,sample(held[keep]))
        for (ctx,f,alg),(c,h,x) in data.items():
            cuts = np.quantile(c[ci],1-np.array(TARGETS),axis=1,method='linear').T
            for tag,(idx,hix) in test.items():
                ref = h[idx]
                fpr = (ref[hix,None]>cuts[:,None,:]).mean(axis=1)
                for group in (COHORTS if f!='S' else ('M3',)):
                    ix = selected[group]
                    tpr = (x[ix][:,:,:,None]>cuts[:,None,None,:]).mean(axis=1)
                    auc,tail = roc_values(ref,x,hix,ix)
                    z = np.concatenate((cuts,fpr,tpr[:,:,0],tpr[:,:,1],auc,tail),axis=1)
                    out.setdefault((tag,group,ctx,f,alg),[]).append(z)
    result = {k:np.concatenate(v) for k,v in out.items()}
    if len(keep) == len(held):
        for (_,g,ctx,f,alg),v in list(result.items()):
            result['title_dedup',g,ctx,f,alg] = v
    return result


def contrasts(hist):
    """Rows include the original point at position 0, followed by resampling draws."""
    deltas = {k:z[:,5::2]-z[:,4::2] for k,z in hist.items()}
    out = {}
    for tag,g in product(HELD,COHORTS):
        for f in ('LS' if g=='M3' else 'L'):
            for ctx in CTX:
                v = [deltas[tag,g,ctx,'Q',a]-deltas[tag,g,ctx,f,a] for a in ALGS]
                for label,values in zip(('G_lapd','G_fast','J'), (*v,v[1]-v[0])):
                    out[tag,g,ctx,f,label] = values
            out[tag,g,'P0_minus_P1a',f,'J'] = out[tag,g,'P0',f,'J']-out[tag,g,'P1a',f,'J']
        if g=='M3':
            for ctx in CTX:
                out[tag,g,ctx,'S_minus_L','J'] = out[tag,g,ctx,'S','J']-out[tag,g,ctx,'L','J']
    return out


def interval(x):
    lo,hi = np.quantile(x[1:],[.025,.975])
    return float(x[0]),float(lo),float(hi)


def contrast_rows(both):
    out = []
    for k,v in both['RAID'].items():
        tag,g,ctx,f,label = k
        other = both['HC3'][k]
        for ds,z in zip((*SETS,'equal'),(v,other,(v+other)/2)):
            for i,metric in enumerate(METRICS):
                units,scale = ('auc',1) if i==2 else ('pp',100)
                point,lo,hi = interval(z[:,i]*scale)
                out.append(dict(dataset=ds,held=tag,cohort=g,context=ctx,external=f,contrast=label,
                                metric=metric,units=units,estimate=point,lo=lo,hi=hi))
    return out


def cell_rows(ds,hist,labels,keep):
    sub,rest,cal,held = labels
    for (tag,g,ctx,f,alg),z in hist.items():
        n = {'M2':len(sub)+len(rest),'M3':len(sub),'rest':len(rest)}[g]
        nt = len(held) if tag=='original' else len(keep)
        for i,metric in enumerate(METRICS):
            rates = z[:,4+2*i:6+2*i]
            row = dict(dataset=ds,held=tag,cohort=g,context=ctx,scorer=f,algorithm=alg,
                       metric=metric,n=n,n_cal=len(cal),n_test=nt,
                       target=TARGETS[i] if i<2 else '',held_fp=round(z[0,i+2]*nt) if i<2 else '')
            for field,vec in [('threshold',z[:,i]),('held_fpr',z[:,i+2]),('off',rates[:,0]),
                              ('on',rates[:,1]),('delta',rates[:,1]-rates[:,0])]:
                triple = ('','','') if i>=2 and field in ('threshold','held_fpr') else interval(vec)
                for suffix,value in zip(('','_lo','_hi'),triple):
                    row[field+suffix] = value
            yield row


def diagnostics(ds,data,labels,keep):
    margins,curve = [],[]
    nsub = len(labels[0])
    for (ctx,f,alg),(c,h,x) in data.items():
        groups = {'M3':x[:nsub]}
        if f != 'S':
            groups.update(M2=x,rest=x[nsub:])
        iqr = np.diff(np.quantile(c,[.25,.75]))[0]
        for g,y in groups.items():
            keys = dict(dataset=ds,cohort=g,context=ctx,scorer=f,algorithm=alg,n=len(y))
            for alpha in (.001,.0025,.005,.0075,.01,.02,.05):
                threshold = np.quantile(c,1-alpha)
                hit = y > threshold
                off,on = hit.mean(axis=0)
                curve.append(dict(**keys,target=alpha,expected_cal_tail=len(c)*alpha,threshold=threshold,
                                  held_fpr=float(np.mean(h>threshold)),dedup_fpr=float(np.mean(h[keep]>threshold)),
                                  off=off,on=on,delta_pp=100*(on-off),lost=int(np.sum(hit[:,0]&~hit[:,1])),
                                  gained=int(np.sum(~hit[:,0]&hit[:,1]))))
                if alpha in TARGETS:
                    for mode,values in zip(('OFF','ON100','ON_minus_OFF','human_test'),
                                            (y[:,0]-threshold,y[:,1]-threshold,y[:,1]-y[:,0],h-threshold)):
                        q = np.quantile(values,[.05,.25,.5,.75,.95])
                        crossings = {}
                        if mode in MODES:
                            for label, switched in (('lost',hit[:,0]&~hit[:,1]), ('gained',~hit[:,0]&hit[:,1])):
                                distances = np.abs(values[switched])
                                crossings[label+'_n'] = len(distances)
                                crossings[label+'_median_abs_distance'] = float(np.median(distances)) if len(distances) else ''
                                crossings[label+'_near_n'] = int((distances<=.1*iqr).sum()) if iqr>0 else ''
                        margins.append(dict(**keys,target=alpha,series=mode,series_n=len(values),cal_iqr=iqr,**crossings,
                            mean=float(np.mean(values)),q05=q[0],q25=q[1],q50=q[2],q75=q[3],q95=q[4],
                            fraction_abs_le_0_1_cal_iqr=float(np.mean(np.abs(values)<=.1*iqr)) if iqr>0 else '',
                            fraction_equal_zero=float(np.mean(values==0))))
    return margins,curve


def parity(src,rows):
    ref = dict(M2=src.csv('m2_template_decomp'),M3=src.csv('m3_cross_matrix'))
    checks = []
    for row in rows:
        g = row['cohort']
        if row['held'] != 'original' or g == 'rest':
            continue
        match = {k:row[k] for k in ('dataset','algorithm','context')}
        match['target'] = row['target'] or .01
        if g == 'M2':
            match.update(family=row['scorer'])
        else:
            match.update(scorer=row['scorer'],generator='Q')
        record = unique(ref[g],**match)
        fields = {'n':'n' if g=='M2' else 'common'}
        if row['target']:
            fields.update(off='off',on='on',delta='delta',threshold='threshold',
                          held_fpr='fpr' if g=='M2' else 'held_fpr')
        else:
            prefix = 'auc_' if row['metric']=='AUROC' else 'avg_tpr_'
            fields.update(off=prefix+'off',on=prefix+'on')
        for key,source in fields.items():
            err = abs(float(row[key])-float(record[source]))
            checks.append(dict(dataset=row['dataset'],cohort=g,context=row['context'],scorer=row['scorer'],
                          algorithm=row['algorithm'],metric=row['metric'],field=key,
                          actual=row[key],reference=record[source],abs_error=err,passed=int(err<=1e-9)))
    return checks


def run(base,out,work,reps,seed):
    from a1_contrasts import Inputs, save
    base,out,work = [Path(p).resolve() for p in (base,out,work)]
    for p in (out,work):
        need(not any(p.is_relative_to(base/'runs'/r) for r in ('P01','P01d','P01e_A_v2','P02')),
             'protected output')
        p.mkdir(exist_ok=True,parents=True)
    need(not out.is_relative_to(work) and not work.is_relative_to(out),'private/public overlap')
    need(reps>=2, 'too few replicates')
    src = Inputs(base)
    src.verify()
    contracts = json.loads(src.read('runs/P01d/report/m2_m3_cache_audit.json'))
    for family in ('Q','L'):
        need(set(CTX) <= set(unique(contracts,family=family)['shared_contexts']), 'P0/P1a cache mismatch')
    cells,margins,curves,both = [],[],[],{}
    for i,ds in enumerate(SETS):
        data,labels,keep = load_data(src,ds)
        print(ds, 'loaded. Starting paired bootstrap', flush=True)
        draws = simulate(data,labels,keep,reps,[seed,i])
        cells.extend(cell_rows(ds,draws,labels,keep))
        both[ds] = contrasts(draws)
        m,c = diagnostics(ds,data,labels,keep)
        margins.extend(m)
        curves.extend(c)
    checks = parity(src,cells)
    save(work,'joint_inputs.json',src.hashes)
    save(out,'joint_parity.csv',checks)
    need(len(checks)==720 and all(r['passed'] for r in checks), ('point parity failed',len(checks)))
    comparisons = contrast_rows(both)
    save(out,'joint_cells.csv',cells)
    save(out,'joint_contrasts.csv',comparisons)
    save(out,'joint_curve.csv',curves)
    save(out,'joint_margins.csv',margins)
    save(out,'joint_run.json',dict(analysis='exploratory_Qwen_only',seed=seed,reps=reps,numpy=np.__version__,
          inputs_sha256=hashlib.sha256((work/'joint_inputs.json').read_bytes()).hexdigest(),
          file_count=len(src.hashes),passed_parity=len(checks),cells=len(cells),contrasts=len(comparisons),
          sizes=SIZE,held_RAID=[999,993],units='cells are proportions. contrast units per row.',
          strata='dataset, domain, AI M3 membership. Joint thresholds refit per replicate.',
          interval='pointwise bootstrap percentile 95%. No multiplicity adjustment.'))
    print('F1-F7 completed', flush=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('base','out','work'):
        ap.add_argument('--'+arg,type=Path,required=True)
    ap.add_argument('--reps',type=int,default=5000)
    ap.add_argument('--seed',type=int,default=20261212)
    run(**vars(ap.parse_args()))
