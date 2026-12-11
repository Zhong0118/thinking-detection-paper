"""P01e CPU. Read P01/P01d only. All papers' rates in this file are proportions unless marked pp."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import numpy as np

ALGS = ('lapd', 'fast')
SCORERS = ('Q', 'S', 'L')
MODES = ('OFF', 'ON100')
DATASETS = ('RAID', 'HC3')
ARMS = ('M3', 'M2')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def one(rows, **eq):
    match = [row for row in rows if all(row[k] == v for k, v in eq.items())]
    require(len(match) == 1, f'expected one record, found {len(match)} for {eq}')
    return match[0]


def save(out, name, rows):
    buf = io.StringIO()
    if name.endswith('.json'):
        json.dump(rows, buf, sort_keys=True, indent=2, allow_nan=False)
    else:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path = out / name
    tmp = out / (name + f'.{os.getpid()}.tmp')
    tmp.write_bytes(buf.getvalue().encode('utf8'))
    tmp.replace(path)


class Inputs:
    def __init__(self, base):
        self.base = base
        self.hashes = {}

    def read(self, rel):
        raw = (self.base / rel).read_bytes()
        self.hashes[str(rel)] = hashlib.sha256(raw).hexdigest()
        return raw.decode('utf8')

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.read('runs/P01d/report/' + name + '.csv'))))

    def jsonl(self, rel):
        return [json.loads(line) for line in self.read(rel).splitlines() if line.strip()]

    def verify(self):
        r = 'runs/P01d/report/'
        lock = json.loads(self.read(r + 'primary_algorithm.json'))
        require([lock[k] for k in ('primary','secondary','context','window','fpr','dataset_weights')]
                == ['lapd','fast','P1a','W150',.01,[.5,.5]], 'unexpected P01d lock')
        audit = json.loads(self.read(r + 'm2_m3_cache_audit.json'))
        for scorer in ('Q','L'):
            row = one(audit, family=scorer)
            require('P1a' in row['shared_contexts'] and row['m2_contract_sha256'] == row['m3_contract_sha256'],
                    'M2/M3 cache mismatch')
            for scope in ('base','smolgen'):
                path = f'runs/P01d/audit/contracts/{scorer}_{scope}.json'
                self.read(path)
                require(self.hashes[path] == row['m2_contract_sha256'], f'cache contract changed {path}')

    def scores(self, scope, f, ds, domain):
        src = self.base / f'runs/P01d/scores/{scope}/{f}/{ds}/P1a'
        table = {k: {} for k in (*MODES, 'calibration', 'human_test')}
        files = sorted(src.glob('*.jsonl'))
        require(files, f'no scores at {src}')
        for p in files:
            for item in self.jsonl(p.relative_to(self.base)):
                q, c = item['qid'], item['condition']
                require(c in table and q not in table[c] and domain.get(q) == item['domain'],
                        f'unknown, duplicate or wrong-domain score at {p}')
                score = [float(item[a]) for a in ALGS]
                require(np.isfinite(score).all(), f'nonfinite score at {p}')
                table[c][q] = score
        return table

    def load(self, ds):
        split = {}
        for s in ('test','calibration','human_test','S60'):
            run = 'P01d' if s == 'S60' else 'P01'
            path = f'runs/{run}/splits/{ds}-{s}.jsonl'
            rows = self.jsonl(path)
            split[s] = {r['qid']: r['domain'] for r in rows}
            require(len(split[s]) == len(rows) > 0, f'duplicate ID or empty split {s}')
            if s == 'S60':
                frozen = self.read('runs/P01d/report/frozen_prompts.md')
                require(f'{ds}-S60.jsonl {self.hashes[path]}' in frozen, 'S60 fingerprint mismatch')
        domain = {}
        for s in ('test','calibration','human_test'):
            require(domain.keys().isdisjoint(split[s]), f'overlapping split IDs {s}')
            domain.update(split[s])
        eligible = set(split['S60'])
        require(split['S60'].items() <= split['test'].items(), 'S60 not nested in P01 test')
        # Restore the original all-context intersection from the P01d exclusion ledger.
        ledger = self.csv('m3_valid')
        common = eligible.copy()
        raw = {}
        for f in SCORERS:
            for gen, scope in [('Q', 'matrix' if f == 'S' else 'base'), ('S','smolgen')]:
                v = raw[gen,f] = self.scores(scope, f, ds, domain)
                for mode in MODES:
                    pool = set(split['test']) if scope == 'base' else eligible
                    require(set(v[mode]) <= pool, 'unexpected AI ID')
                    for ctx in (('P0','P1a') if f == 'L' else ('P0','P1a','P1b')):
                        row = one(ledger, dataset=ds, context=ctx, generator=gen, scorer=f, mode=mode)
                        exc = set(json.loads(row['excluded']))
                        require(exc <= eligible and len(eligible-exc) == int(row['n']), 'invalid exclusions')
                        if ctx == 'P1a':
                            require(eligible.intersection(v[mode]) == eligible-exc, 'score IDs differ from ledger')
                        common -= exc
                if gen == 'Q':
                    for c in ('calibration','human_test'):
                        require(set(v[c]) == set(split[c]), f'human IDs differ for {f}/{c}')
        qfull = [set(raw['Q',f][c]) for f in ('Q','L') for c in MODES]
        require(qfull[:2] == qfull[2:], 'M2 Q and L AI IDs do not align')
        full = set.intersection(*qfull)
        require(common and common <= full, 'empty or incompatible common sample')
        ids = {'M3':sorted(common), 'M2':sorted(full), 'cal':sorted(split['calibration']),
               'held':sorted(split['human_test'])}
        labels = {key: [domain[q] for q in val] for key,val in ids.items()}
        # Human axes: example, scorer, algorithm. AI axes: example, mode, algorithm.
        def people(c, key):
            return np.array([[raw['Q',f][c][q] for f in SCORERS] for q in ids[key]])
        ai = {}
        for arm in ARMS:
            for (gen,f),v in raw.items():
                if arm == 'M2' and (gen != 'Q' or f == 'S'):
                    continue
                ai[arm,gen,f] = np.array([[v[c][q] for c in MODES] for q in ids[arm]])
        return people('calibration','cal'), people('human_test','held'), ai, labels


def draw(labels, rng, size):
    """Resample within domains. The same matrix indexes all algorithms and modes."""
    labels = np.array(labels)
    strata = [np.flatnonzero(labels == d) for d in np.unique(labels)]
    return np.concatenate([rng.choice(k, (size, len(k))) for k in strata], axis=1)


def simulate(cal, held, ai, labels, reps, seed):
    # Each dataset uses an independent random stream. Row 0 is the original sample.
    rng = np.random.default_rng(seed)
    hist = {k: [] for k in ai}
    for start in range(0, reps+1, 32):
        size = min(32, reps+1-start)
        ix = {k:draw(v, rng, size) for k,v in labels.items()}
        if not start:
            for k,v in labels.items():
                ix[k][0] = np.arange(len(v))
        cut = np.quantile(cal[ix['cal']], .99, axis=1)  # original linear quantile
        fpr = (held[ix['held']] > cut[:,None,:,:]).mean(axis=1)
        for key, values in ai.items():
            arm, gen, f = key
            s = SCORERS.index(f)
            onoff = (values[ix[arm]] > cut[:,None,s,None,:]).mean(axis=1)
            hist[key].append(np.concatenate((cut[:,s,None,:],fpr[:,s,None,:],onoff),axis=1))
    return {k:np.concatenate(x) for k,x in hist.items()}


def contrasts(hist):
    delta = {k:v[:,3,:]-v[:,2,:] for k,v in hist.items()}
    q = delta['M3','Q','Q'] - delta['M3','Q','S']
    s = delta['M3','S','S'] - delta['M3','S','Q']
    return {'M3_I':(q+s)/2, 'M3_Q_own_minus_S':q, 'M3_S_own_minus_Q':s,
            'M3_Q_own_minus_L':delta['M3','Q','Q']-delta['M3','Q','L'],
            'M3_S_own_minus_L':delta['M3','S','S']-delta['M3','S','L'],
            'M2_Q_own_minus_L':delta['M2','Q','Q']-delta['M2','Q','L']}


def average(left, right):
    return {k: (left[k]+right[k])/2 for k in left}


def contrast_rows(ds, vals):
    rows = []
    for name, v in vals.items():
        for alg, z in zip((*ALGS, 'fast_minus_lapd'), (v[:,0], v[:,1], v[:,1]-v[:,0])):
            lo, hi = np.quantile(z[1:], [.025,.975])
            rows.append(dict(dataset=ds, contrast=name, algorithm=alg, context='P1a', target=.01,
                             estimate_pp=100*z[0], lo_pp=100*lo, hi_pp=100*hi))
    return rows


def cells(ds, hist, labels):
    for (arm,gen,f),v in hist.items():
        for j, alg in enumerate(ALGS):
            cut,fp,off,on = v[0,:,j]
            f_lo,f_hi = np.quantile(v[1:,1,j],[.025,.975])
            d_lo,d_hi = np.quantile(v[1:,3,j]-v[1:,2,j],[.025,.975])
            yield dict(dataset=ds,arm=arm,generator=gen,scorer=f,algorithm=alg,context='P1a',target=.01,
                       n=len(labels[arm]),n_cal=len(labels['cal']),n_test=len(labels['held']),
                       threshold=cut,held_fp=int(round(fp*len(labels['held']))),held_fpr=fp,
                       fpr_lo=f_lo,fpr_hi=f_hi,off=off,on=on,delta=on-off,delta_lo=d_lo,delta_hi=d_hi)


def parity(src, cell_rows, effect_rows):
    def published(name):
        return [v for v in src.csv(name) if v['context']=='P1a' and float(v['target'])==.01]
    m3,m2 = published('m3_cross_matrix'), published('m2_template_decomp')
    report = []

    def check(key, field, calc, saved):
        err = abs(calc-float(saved))
        report.append(dict(key=key,field=field,computed=calc,reference=saved,absolute_error=err,
                           within_tolerance=int(err<=1e-10)))

    for row in cell_rows:
        args = dict(dataset=row['dataset'],algorithm=row['algorithm'])
        f,g = row['scorer'],row['generator']
        key = '/'.join(row[k] for k in ('dataset','arm','generator','scorer','algorithm'))
        fields = dict(off='off',on='on',delta='delta',threshold='threshold')
        if row['arm']=='M3':
            ref = one(m3, **args, scorer=f,generator=g)
            fields.update(n='common',held_fpr='held_fpr')
        else:
            ref = one(m2, **args, family=f)
            fields.update(n='n',n_cal='n_cal',n_test='n_test',held_fpr='fpr',held_fp='fp')
        for k, field in fields.items():
            check(key,k,row[k],ref[field])
    for row in effect_rows:
        ds,alg,name = row['dataset'],row['algorithm'],row['contrast']
        if alg not in ALGS or not name.startswith('M3_') or (ds=='equal' and name!='M3_I'):
            continue
        metric = 'TPR_I' if name=='M3_I' else 'TPR_'+name[3:]+'_delta'
        ref = one(m3,dataset=ds,algorithm=alg,metric=metric)
        check(f'{ds}/{name}/{alg}','estimate_proportion',row['estimate_pp']/100,ref['value'])
    return report


def run(base, out, reps=5000, seed=20261212):
    require(reps >= 2, 'need at least two draws')
    base, out = Path(base).resolve(), Path(out).resolve()
    for name in ('P01','P01d','P02'):
        require(not out.is_relative_to(base/'runs'/name), f'protected output {name}')
    src = Inputs(base)
    src.verify()
    sizes, cell_rows, effects = {}, [], {}
    for i,ds in enumerate(DATASETS):
        cal,held,ai,labels = src.load(ds)
        sizes[ds] = {k:len(v) for k,v in labels.items()}
        hist = simulate(cal, held, ai, labels, reps, [seed,i])
        cell_rows.extend(cells(ds,hist,labels))
        effects[ds] = contrasts(hist)
    effects['equal'] = average(effects['RAID'],effects['HC3'])
    effect_rows = [r for ds,v in effects.items() for r in contrast_rows(ds,v)]
    checks = parity(src, cell_rows, effect_rows)
    out.mkdir(parents=True,exist_ok=True)
    save(out,'a1_parity.csv',checks)
    require(all(c['within_tolerance'] for c in checks),'point mismatch, inspect a1_parity.csv')
    save(out,'a1_cells.csv',cell_rows)
    save(out,'a1_contrasts.csv',effect_rows)
    save(out,'a1_run.json',dict(reps=reps,seed=seed,numpy=np.__version__,sizes=sizes,
         point_checks=len(checks),formula='ON100-OFF; paired domain bootstrap; 99% linear quantile; strict >',
         units='contrasts in pp, cell rates in proportions; percentile CIs include calibration resampling',
         scope='P1a W150. M2 contains M3, not independent. Extra contrasts exploratory.',
         inputs=src.hashes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--reps',type=int,default=5000)
    parser.add_argument('--seed',type=int,default=20261212)
    run(**vars(parser.parse_args()))
