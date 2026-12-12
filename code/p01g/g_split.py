"""Freeze new generation prompts from historical P01 calibration, before scoring.

Uses Python standard library. Reads frozen JSONL and streams RAID train.csv once.
No P01 files are modified. Only split_counts.csv may leave the private host.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
from collections import Counter, defaultdict

VERSION = 'P01g-A-v1-split-20261212'
QUOTAS = {('RAID', d): (40, 4) for d in ('books', 'news', 'wiki')}
QUOTAS[('HC3', 'reddit_eli5')] = (120, 12)
ROLES = ('formal', 'warm', 'calibration', 'human_test')
EXPECTED = {'RAID': (3897, 999), 'HC3': (4996, 1000)}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode('utf8')).hexdigest()


def norm(s):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', s).casefold())


def load(base, expected=EXPECTED):
    folder = base / 'runs/P01/splits'
    fingerprints, rows, index = {}, [], {}
    def read(name):
        raw = (folder / name).read_bytes()
        fingerprints[name] = digest(raw)
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    for ds, (ncal, ntest) in expected.items():
        for role, size in [('calibration', ncal), ('human_test', ntest),
                           ('test', 300), ('warm', 30), ('replacements', None)]:
            name = f'{ds}-{role}.jsonl'
            data = read(name)
            check(size is None or len(data) == size, 'unexpected denominator: ' + name)
            for r in data:
                qid = r['qid']
                check(re.fullmatch(r'[A-Za-z0-9_-]+', qid) and r.get('dataset', ds) == ds
                      and (ds, r['domain']) in QUOTAS, 'bad split key: ' + name)
                if role != 'replacements':
                    check(qid not in index, 'duplicate qid in primary history')
                    index[qid] = r
                    check(len(r['cleaned'].split()) >= 150 and isinstance(r['title'], str),
                          'missing frozen W150 or title')
                rows.append(dict(r, dataset=ds, prior=role))

    smoke = read('RAID-smoke.jsonl')
    check(Counter(r['ai'] for r in smoke) == {0:200, 1:200}, 'unexpected smoke size')
    check(len({r['qid'] for r in smoke}) == len(smoke), 'duplicate smoke key')
    for r in smoke:
        if r['ai'] == 0:
            check(r['qid'] in index and index[r['qid']]['human'] == r['text'], 'smoke human mismatch')
        rows.append(dict(qid=r['qid'], dataset='RAID', prior='smoke', raw_smoke=r['text']))
    # A P01 human id starts with raid-, whereas a smoke AI id starts with smoke-.
    # Old replacements may duplicate a calibration or held qid.
    by_raw_id = defaultdict(list)
    for r in rows:
        if r['dataset'] == 'RAID':
            ident = r['qid'].partition('-')
            check(ident[0] in ('raid','smoke') and ident[2], 'bad RAID id prefix')
            by_raw_id[ident[2]].append(r)
    csv.field_size_limit(sys.maxsize)
    path = base / 'data/p01/train.csv'
    raw_links = {}
    with path.open(encoding='utf8', newline='') as f:
        for src in csv.DictReader(f):
            hits = by_raw_id.pop(src['id'], ())
            for r in hits:
                model = 'gpt4' if r['qid'].startswith('smoke-') else 'human'
                check(src['model'] == model and src['attack'] == 'none' and src['source_id'].strip(),
                      'RAID source mismatch')
                check(all(r.get(k, src[k]) == src[k] for k in ('title','domain')), 'RAID title drift')
                check(r.get('raw_smoke', r.get('human', src['generation'])) == src['generation'],
                      'RAID text drift')
                r.update(title=src['title'], domain=src['domain'], source=src['source_id'])
                raw_links[r['qid']] = [r['source'], r['title'], digest(src['generation'])]
            if not by_raw_id:
                break
    check(not by_raw_id, 'missing RAID rows in local train.csv')
    fingerprints['train.csv:linked_rows_only'] = digest(json.dumps(raw_links, sort_keys=True))
    return rows, fingerprints


def keys(r):
    yield 'qid', r['qid']
    title = norm(r['title'])
    if title:
        yield 'title', digest(title)
    if r.get('source'):
        yield 'raid_source', r['source']
    text = r.get('cleaned', r.get('raw_smoke', ''))
    if text.strip():
        for code, value in [('full', text), ('w150', ' '.join(text.split()[:150]))]:
            val = norm(value)
            if val:
                yield code, digest(val)


def split(rows, quotas=QUOTAS):
    # Key sharing is transitive. No generated prompts or detector scores enter the ordering.
    parent = list(range(len(rows)))
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = {}
    for i, r in enumerate(rows):
        for k in keys(r):
            parent[root(i)] = root(first.setdefault(k, i))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[root(i)].append(r)
    stats = {ds_dom: Counter() for ds_dom in quotas}
    eligible, kept = defaultdict(list), []
    def cell(r):
        return r['dataset'], r['domain']
    def add(r, role):
        data = {k:r[k] for k in ('dataset','domain','qid')}
        data.update(role=role)
        if role in ('warm','formal'):
            check(isinstance(r['user'], str) and r['title'] in r['user'] and
                  r['cleaned'] not in r['user'], 'unsafe or missing frozen prompt')
            data['user'] = r['user']
        kept.append(data)
        stats[cell(r)][role] += 1
    for cluster in groups.values():
        cand = [r for r in cluster if r['prior'] in ('calibration','human_test')]
        if not cand:
            continue
        for r in cand:
            stats[cell(r)]['old_' + r['prior']] += 1
        if len(cand) != len(cluster):
            for r in cand:
                stats[cell(r)]['blocked_old_use'] += 1
            continue
        best = min(cand, key=lambda r: (r['prior'] != 'human_test', r['qid']))
        for r in cand:
            if r is not best:
                stats[cell(r)]['duplicate_group'] += 1
        if best['prior'] == 'human_test':
            add(best, 'human_test')
        elif norm(best['title']):
            eligible[cell(best)].append(best)
        else:
            stats[cell(best)]['empty_title'] += 1
    summary = []
    for key, (formal, warm) in quotas.items():
        ds, dom = key
        pool = sorted(eligible[key], key=lambda r: digest('|'.join((VERSION,ds,dom,r['qid']))))
        check(len(pool) > formal + warm, 'insufficient unique calibration titles for ' + dom)
        for i, r in enumerate(pool):
            add(r, 'formal' if i < formal else 'warm' if i < formal + warm else 'calibration')
        counts = stats[key]
        cols = ('old_calibration','old_human_test','blocked_old_use','duplicate_group','empty_title',*ROLES)
        check(sum(counts[k] for k in cols[:2]) == sum(counts[k] for k in cols[2:]), 'ledger mismatch')
        check(counts['human_test'] > 0, 'empty human_test stratum')
        summary.append(dict(dataset=ds, domain=dom, **{k:counts[k] for k in cols},
                            prompts_from_old_calibration=formal + warm))
    check(len(kept) == len({r['qid'] for r in kept}), 'non-unique final qid')
    return sorted(kept, key=lambda r:(r['dataset'],r['role'],r['domain'],r['qid'])), summary


def save(path, payload):
    raw = payload.encode('utf8')
    if path.is_symlink():
        raise ValueError('symlink output rejected')
    if path.exists():
        check(path.read_bytes() == raw, 'different content exists, use a fresh RID: ' + path.name)
        return
    # Exclusive writes prevent accidental replacement. A partial write requires a new RID.
    with path.open('xb') as f:
        f.write(raw)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('work','out'):
        ap.add_argument('--' + arg, type=Path, required=True)
    a = ap.parse_args()
    os.umask(0o077)
    base, work, out = [p.resolve() for p in (Path(os.environ['BASE_DIR']), a.work, a.out)]
    for p in (work, out):
        check((base/'runs') in p.parents and p.relative_to(base/'runs').parts[0].lower().startswith('p01g'),
              'expected a new BASE_DIR/runs/P01g* directory')
    check(work != out and out not in work.parents and work not in out.parents, 'separate private and export trees')
    rows, inputs = load(base)
    items, summary = split(rows)
    data = ''.join(json.dumps(r, sort_keys=True, ensure_ascii=False)+'\n' for r in items)
    csvbuf = io.StringIO()
    writer = csv.DictWriter(csvbuf, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
    manifest = dict(version=VERSION, inputs=inputs, code_sha256=digest(Path(__file__).read_bytes()),
                    split_sha256=digest(data), counts_sha256=digest(csvbuf.getvalue()),
                    note='New generation on historical calibration titles. Historical human scores were used before.')
    for p in (work, out):
        p.mkdir(parents=True, exist_ok=True)
    save(work/'split.jsonl', data)
    save(work/'split_manifest.json', json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    save(out/'split_counts.csv', csvbuf.getvalue())
    print('split_sha256', manifest['split_sha256'], 'rows', len(items))


if __name__ == '__main__':
    main()
