"""P01g G0. Read private P01f F9 caches, verify 59 topics, then add 60-topic sensitivity.

Run on school with PYTHONPATH=code/p01f:code/p01e:code/p01d:code/p01
and BASE_DIR from env.sh. No GPU, weights, generation, or historical writes.
Only aggregate rows leave the private cache. All contrasts are exploratory.
"""
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
import numpy as np
import visible as v

RID = 'F_20261211T182433Z'
EXPORT = 'export_full_265eb06bb886997b'
PHASES = ('q', 'l', 's2')
SEED, REPS = 20261212, 5000
KEYS = ('dataset', 'detector', 'metric', 'contrast')
V_SHA = '68be417fc79f40e1d98e979a0dc1f7d3f1a322a70fc5ad36df4d998519c52d51'
MANIFEST_SHA = 'bb1359a5c467edb103565370cc86f44d501fd787243db01cd5b757ebd12f6e27'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def forbidden(*args, **kwargs):
    raise RuntimeError('Read-only cache audit. Cannot write or score.')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(folder):
    need(sha(Path(v.__file__)) == V_SHA, 'Use the executed code/p01f/visible.py from 821d6dd')
    manifest = folder / 'SHA256SUMS'
    need(sha(manifest) == MANIFEST_SHA, 'P01f full manifest drift')
    hashes = {s[1]: s[0] for s in (line.split('  ', 1) for line in manifest.read_text().splitlines())}
    for name in ['summary/visible_f9.csv', 'm4check/m4_cache.json', *[p+'/visible_run.json' for p in PHASES]]:
        need(sha(folder/name) == hashes[name], 'Altered source '+name)
    with (folder/'summary/visible_f9.csv').open(newline='', encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    need(len(rows) == 223, 'F9 reference row count')
    return rows


def read_scores(base, root, folder):
    import m4_repair as e
    args = SimpleNamespace(base=base, work=root/'private/visible', news_only=False)
    m4 = base/'runs/P01e_A_v2'/v.RID/'private/m4/manifest.json'
    need(e.digest(v.read(m4)) == v.read(folder/'m4check/m4_cache.json')['manifest'], 'M4 changed')
    store, eligible, tags, ids = {}, {}, {}, None
    # acquire(False) verifies source and item hashes. Missing caches must fail closed.
    with patch.object(v, 'put', forbidden), patch.object(v, 'load_scorer', forbidden), patch.object(e, 'atomic', forbidden):
        for phase in PHASES:
            lock = v.read(args.work/phase/'source.json')
            need(lock == v.read(folder/phase/'visible_run.json')['source_sha256'], 'Source lock changed')
            st, (seen, subjects, _, labels) = v.acquire(args, phase, False)
            need(ids is None or ids == subjects, 'Cohort mismatch')
            ids = subjects
            need(all(eligible.get(k, x) == x for k, x in seen.items()), 'Eligibility mismatch')
            need(all(tags.get(k, x) == x for k, x in labels.items()), 'Domain mismatch')
            store[phase] = st
            eligible.update(seen)
            tags.update(labels)
    return store, eligible, tags, ids


def direct_effect(z):
    # Axes after cohort bootstrap are replicate, body, detector. No OFF placeholder.
    need(z.ndim == 3 and z.shape[1] == 4, 'Require ON_A, ON_B, PLAN_A, PLAN_B')
    return {'think_minus_plan': (z[:, 0]+z[:, 1])/2 - (z[:, 2]+z[:, 3])/2}


def cohorts(inputs, four, reps=REPS):
    store, eligible, tags, ids = inputs
    need(v.BODY == ('OFF', 'ON100', 'ON100-B', 'PLAN-A', 'PLAN-B'), 'Body order drift')
    ds_rows = {}
    # Local overrides only during cohort(). No source or data mutation.
    with patch.object(v, 'BODY', v.BODY[1:] if four else v.BODY), \
            patch.object(v, 'effects', direct_effect if four else v.effects):
        for i, ds in enumerate(('RAID', 'HC3')):
            methods, meta, boot, _ = v.cohort(
                store, eligible, tags, ds, 'W150', ids[ds], 'F9', reps, SEED+100+i)
            need(methods == ['lapd_Q', 'fast_Q', 'lapd_L', 'fast_L', 'S2'], 'Wrong detectors')
            ds_rows[ds] = meta, boot
    raid, hc3 = ds_rows['RAID'], ds_rows['HC3']
    eq = dict(raid[0], dataset='equal')
    for name in ('n', 'n_cal', 'n_test'):
        eq[name] = raid[0][name]+hc3[0][name]
    ds_rows['equal'] = eq, {k: (raid[1][k]+hc3[1][k])/2 for k in raid[1] if k[0] != 'threshold'}
    return methods, ds_rows


def parity(actual, expected):
    def index(rows):
        ans = {tuple(r[k] for k in KEYS):r for r in rows}
        need(len(ans) == len(rows), 'Duplicate F9 row')
        return ans
    a, b = index(actual), index(expected)
    need(a.keys() == b.keys() and a, 'F9 keys changed')
    errs = []
    for k, r in a.items():
        for col in ('units', 'n', 'n_cal', 'n_test', 'reps', 'held_fp'):
            need(str('' if r[col] is None else r[col]) == b[k][col], 'F9 metadata mismatch '+str(k))
        for col in ('estimate', 'lo', 'hi'):
            errs.append(abs(float(r[col])-float(b[k][col])))
    need(np.isfinite(errs).all() and max(errs) <= 1e-9, 'F9 estimate or interval mismatch')
    return len(errs), max(errs)


def contrasts(x, methods):
    z = {m:x[:, j] for j, m in enumerate(methods)}
    z['G_LAPD'] = z['lapd_Q'] - z['lapd_L']
    z['G_Fast'] = z['fast_Q'] - z['fast_L']
    z['J_QL'] = z['G_Fast'] - z['G_LAPD']
    return z


def report(methods, cohorts_by_ds, four, checked):
    rows = []
    nr, nh = [cohorts_by_ds[d][0]['n'] for d in ('RAID','HC3')]
    need((nr, nh) == ((30,30) if four else (29,30)), 'Frozen cohort count changed')
    for metric, factor in [('TPR',100), ('AUROC',1)]:
        values = {d: b[metric,'think_minus_plan'] for d, (_,b) in cohorts_by_ds.items()}
        # Independent RNG streams between datasets. Shared questions, calibration
        # and test-human indices within each dataset across all methods/arms.
        values['HC3_minus_RAID'] = values['HC3'] - values['RAID']
        for ds, scores in values.items():
            for method, val in contrasts(scores, methods).items():
                vec = factor*val
                need(len(vec)==REPS+1 and np.isfinite(vec).all(), 'Bad draws')
                lo, hi = np.quantile(vec[1:], [.025,.975])
                rows.append(dict(source_rid=RID, cohort='four_body_60' if four else 'five_body_59',
                    dataset=ds, n_raid=0 if ds=='HC3' else nr, n_hc3=0 if ds=='RAID' else nh,
                    window='W150', target_fpr=0.01, detector=method, metric=metric,
                    contrast='think_minus_plan', units='pp' if factor==100 else 'auc',
                    estimate=vec[0], lo=lo, hi=hi, reps=REPS, verified_scalars=checked[0],
                    parity_max_abs=checked[1], status='exploratory'))
    return rows


def output_file(base, out):
    out = out.resolve()
    rel = out.relative_to(base/'runs')
    need(rel.parts and rel.parts[0].lower().startswith('p01g'), 'Use a new P01g run directory')
    dest = out/'g0_f9.csv'
    need(not dest.exists() and not dest.is_symlink(), 'Refuse overwrite')
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    os.umask(0o077)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    base = Path(os.environ['BASE_DIR']).resolve()
    dest = output_file(base, a.out)
    root = base/'runs/P01f_A_v1'/RID
    folder = root/EXPORT
    expected = reference(folder)
    inputs = read_scores(base, root, folder)
    methods, old = cohorts(inputs, False)
    actual = [row for meta, boot in old.values() for row in v.table(methods,meta,boot)]
    checked = parity(actual, expected)
    result = report(methods, old, False, checked)
    methods, new = cohorts(inputs, True)
    result += report(methods, new, True, checked)
    need(len(result)==128, 'Missing summaries')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print('F9: verified', checked[0], 'historical estimates/bounds. Wrote', len(result), 'rows to', dest)


if __name__ == '__main__':
    main()
