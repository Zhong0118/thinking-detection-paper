"""P01g G0. CPU-only exploratory analysis. Read P01/P01d without changing them.

Use the school p01 Python environment, BASE_DIR and PYTHONPATH=code/p01f:code/p01e.
Keep --work and --out separate under a new $BASE_DIR/runs/P01g* run.
No access to G test outcomes is needed. Release off90.json only after g0_audit.json.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

RID = 'F_20261211T182433Z'
REPS, SEED, BATCH = 5000, 20261212, 64
DS = ('RAID', 'HC3')
KEYS = ('lapd_Q', 'fast_Q', 'lapd_L', 'fast_L')
INPUTS_SHA = '2716e2586aceec9c3bd1834bb181344591679e8d7c92508cfe91f7b019b14921'
CODE_SHA = {'joint.py': '56ff7384a535dc397d7ff69ff43d0bd733b16c9993016e9204723bb7de18363d',
            'a1_contrasts.py': 'aa6eb32968b937635c48d4c05b64704d7e7a82acaac1093c9fc3a9620999b97f'}
ANCHORS = {
    'F1': [17.361761426978834, 12.514869007803783, 22.709601449275368],
    'F5': [27.21683389074694, 21.206229096989986, 33.06410256410256],
    'F4_P0': [2.4435028248587636, -6.807909604519775, 14.209039548022595],
    'F4_P1a': [29.477401129943498, 15.169491525423725, 42.03425141242938],
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, rows):
    if path.suffix == '.json':
        data = json.dumps(rows, sort_keys=True, indent=2, allow_nan=False) + '\n'
    else:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        data = buf.getvalue()
    with path.open('x', encoding='utf8', newline='') as stream:
        stream.write(data)


def paths(base, out, work):
    r = (base/'runs').resolve()
    for p in (out, work):
        require(r in p.parents and p.relative_to(r).parts[0].startswith('P01g'),
                'Use distinct new outputs under $BASE_DIR/runs/P01g*')
    require(out != work and out not in work.parents and work not in out.parents, 'overlap of work and out')
    for p in (out, work):
        p.mkdir(parents=True, exist_ok=True)
    for name in ('g0_audit.json', 'g0_cells.csv', 'g0_contrasts.csv', 'g0_anchors.json'):
        require(not (out/name).exists(), 'G0 output exists, use a new RID')
    require(not (work/'off90.json').exists(), 'off90.json exists, use a new RID')


def stats(x):
    """First draw is the empirical point. Others are exchangeable replicates."""
    x = np.asarray(x, dtype=float)
    require(x.ndim == 1 and len(x) >= 3 and np.isfinite(x).all(), 'invalid draws')
    return [float(x[0]), *np.quantile(x[1:], [.025, .975]).tolist()]


def off90(j, data, labels, keep, index, reps=REPS, batch=BATCH):
    """Reproduce P01f's M2 shared bootstrap index stream exactly, including unused draws.

    Each cell fits the threshold on its own OFF scores and evaluates on the
    same OFF/ON pairs. This in-sample diagnostic has NO FPR constraint.
    """
    rng = np.random.default_rng([SEED, index])
    result = {key: [] for key in KEYS}
    for start in range(0, reps+1, batch):
        size = min(batch, reps+1-start)
        sample = lambda ids: j.draw(ids, size, rng, start == 0)
        a, b, _, hi = map(sample, labels)
        if len(keep) != len(labels[3]):
            sample(labels[3][keep])  # match RNG for title_dedup
        ix = np.c_[a, b+len(labels[0])]
        for key in KEYS:
            alg, f = key.split('_')
            _, h, x = data['P0', f, alg]
            y = x[ix]
            cut = np.quantile(y[:, :, 0], .1, axis=1, method='linear')
            tpr = (y > cut[:, None, None]).mean(axis=1)
            fpr = (h[hi] > cut[:, None]).mean(axis=1)
            result[key].append(np.c_[cut, fpr, tpr])
    return {k: np.concatenate(v) for k, v in result.items()}


def metrics(cells):
    d = {k: v[:, 3]-v[:, 2] for k, v in cells.items()}
    hq = d['fast_Q']-d['lapd_Q']
    hl = d['fast_L']-d['lapd_L']
    return {'H_Q': hq, 'H_L': hl, 'J': hq-hl}


def extract(j, hist, aligned):
    v = j.contrasts(hist)
    old = v['original', 'M2', 'P0', 'L', 'J']
    p0, p1 = [v['original', 'M3', ctx, 'S_minus_L', 'J'][:, 0] for ctx in ('P0', 'P1a')]
    out = {('M3_1pct', 'F4_P0'): p0, ('M3_1pct', 'F4_P1a'): p1,
           ('M3_1pct', 'F4_P1a_minus_P0'): p1-p0,
           ('M2_P0', 'F5_minus_F1'): old[:, 1]-old[:, 0]}
    cells = {'M2_P0_off90_in_sample': aligned}
    for i, tag in enumerate(('M2_P0_1pct', 'M2_P0_0.5pct')):
        block = {}
        for key in KEYS:
            alg, f = key.split('_')
            z = hist['original', 'M2', 'P0', f, alg]
            block[key] = z[:, [i, 2+i, 4+2*i, 5+2*i]]
        cells[tag] = block
        require(np.allclose(metrics(block)['J'], old[:, i], atol=1e-12, rtol=0), 'J sign/order')
    for tag, block in cells.items():
        out.update({(tag, k): vec for k, vec in metrics(block).items()})
    out['M2_P0', 'J_off90_in_sample_minus_F1'] = metrics(aligned)['J']-old[:, 0]
    return cells, out


def anchors(eq):
    actual = {name: stats(eq[key]*100) for name, key in [
        ('F1', ('M2_P0_1pct', 'J')), ('F5', ('M2_P0_0.5pct', 'J')),
        ('F4_P0', ('M3_1pct', 'F4_P0')), ('F4_P1a', ('M3_1pct', 'F4_P1a'))]}
    errors = [abs(x-y) for k, xs in actual.items() for x, y in zip(xs, ANCHORS[k])]
    return dict(rid=RID, expected_pp=ANCHORS, actual_pp=actual, max_abs_error_pp=max(errors),
                passed=max(errors) <= 1e-7)


def run(out, work):
    import joint as j
    import a1_contrasts as e
    os.umask(0o077)
    base = Path(os.environ['BASE_DIR']).resolve(strict=True)
    require(base == Path('/data/zhongxu/thinking-detection-paper'), 'Check BASE_DIR')
    out, work = out.resolve(), work.resolve()
    paths(base, out, work)
    for module in (j, e):
        path = Path(module.__file__)
        require(sha(path.read_bytes()) == CODE_SHA[path.name], 'Code changed: '+str(path))
    src = e.Inputs(base)
    src.verify()
    contracts = json.loads(src.read('runs/P01d/report/m2_m3_cache_audit.json'))
    for f in 'QL':
        require(set(j.CTX) <= set(j.unique(contracts, family=f)['shared_contexts']), 'cache mismatch')
    hist_cells, by_ds, rows, cuts = [], {}, [], {}
    for i, ds in enumerate(DS):
        print('G0 paired bootstrap', ds, flush=True)
        data, labels, keep = j.load_data(src, ds)
        hist = j.simulate(data, labels, keep, REPS, [SEED, i], batch=BATCH)
        hist_cells.extend(j.cell_rows(ds, hist, labels, keep))
        aligned = off90(j, data, labels, keep, i)
        cells, by_ds[ds] = extract(j, hist, aligned)
        cuts[ds] = {k: float(v[0, 0]) for k, v in aligned.items()}
        for protocol, block in cells.items():
            for key, z in block.items():
                rec = dict(dataset=ds, protocol=protocol, detector=key,
                           n=len(labels[0])+len(labels[1]), n_test=len(labels[3]),
                           held_fp=round(z[0, 1]*len(labels[3])))
                for name, vec in [('off', z[:, 2]), ('on', z[:, 3]), ('delta', z[:, 3]-z[:, 2]),
                                  ('held_fpr', z[:, 1])]:
                    for suffix, val in zip(('_pct', '_lo_pct', '_hi_pct'), stats(vec*100)):
                        rec[name+suffix] = val
                rows.append(rec)
    checks = j.parity(src, hist_cells)
    require(len(checks) == 720 and all(x['passed'] for x in checks), 'P01d points mismatch')
    digest = sha(json.dumps(src.hashes, sort_keys=True, indent=2, allow_nan=False).encode())
    require(digest == INPUTS_SHA, 'F1-F7 historical manifest changed')
    by_ds['equal'] = {k: (v+by_ds['HC3'][k])/2 for k, v in by_ds['RAID'].items()}
    audit = anchors(by_ds['equal'])
    write(out/'g0_anchors.json', audit)
    require(audit['passed'], 'F1, F4 or F5 replay failed, check g0_anchors.json')
    contrasts = []
    for ds, block in by_ds.items():
        for (protocol, effect), vec in block.items():
            est, lo, hi = stats(100*vec)
            contrasts.append(dict(dataset=ds, protocol=protocol, estimand=effect, estimate_pp=est,
                                  lo_pp=lo, hi_pp=hi))
    write(out/'g0_cells.csv', rows)
    write(out/'g0_contrasts.csv', contrasts)
    write(work/'off90.json', cuts)
    write(out/'g0_audit.json', dict(
        status='verified', rid=RID, commit='821d6dd13478ab52a0bd36d13fecdeb02e2ba73b',
        old_code=CODE_SHA, script=sha(Path(__file__).read_bytes()), inputs=digest,
        off90_sha256=sha((work/'off90.json').read_bytes()), parity=len(checks),
        seed=SEED, draws=REPS, numpy=np.__version__, batch=BATCH, generator='Qwen only',
        interval='Paired pointwise 95% percentile. Exploratory. Equal weights for RAID and HC3.',
        off90='P0 W150 per dataset and cell. Linear 10th percentile of old OFF, strict >. '
              'Refit per draw. Same questions for old OFF and ON. No FPR target. '
              'Human test uses the original split. Apply point cuts unchanged to NEW Qwen data.',
        cell_units='Levels in %. Delta and its limits in percentage points, including *_pct labels.',
        f4='J(ref S) minus J(ref L). P1a minus P0 computed replicate by replicate.',
        f5='J(0.5% target) minus J(1% target), P0.'))
    print('G0 verified and exported', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    run(**vars(parser.parse_args()))
