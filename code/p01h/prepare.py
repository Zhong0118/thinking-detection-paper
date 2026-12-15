"""Build disjoint English QA and scientific continuation pools without detector scores."""
import hashlib
import html
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from common import OLD, ROOT, table
from g_split import norm, digest
from sources import ARXIV, SE, REVISIONS, SITES
from text_ops import clean, window

DATA = ROOT / 'data/p01h'
H = Path(os.environ['H'])
ROLES = ('calibration', 'human_test', 'prompt')


def plain(text):
    if re.search(r'<(?:pre|code|img)\b|https?://|<blockquote\b', text, re.I):
        return ''
    return clean(' '.join(html.unescape(re.sub('<[^>]+>', ' ', text)).split()))[0]


def question(row, site):
    day = row['date'].replace('/', '-')
    if day >= '2022-01-01':
        return 'date'
    title = plain(row['question'])
    if '?' not in title or len(title.split()) < 8:
        return 'context'
    for a in sorted(row['answers'], key=lambda a: (not a['selected'], -a['pm_score'], a['answer_id'])):
        if not a['author_id'] or a['author_id'] < 1:
            continue
        answer = plain(a['text'])
        if window(answer, 150):
            return dict(qid=f"se-{site}-{row['qid']}", domain=site, title=title, human=answer,
                        author_keys=[site+'-'+str(a['author_id'])], date=day, answer_id=a['answer_id'],
                        url=row['metadata'][0], license='SE dataset CC BY-SA 4.0')
    return 'answer'


def article(row):
    day = str(row['update_date'])[:10]
    if day >= '2022-01-01' or not row['update_date']:
        return 'date'
    if not re.search(r'creativecommons.org/(licenses/(by|by-sa)/|publicdomain/zero/)', row['license'] or ''):
        return 'license'
    authors = sorted({norm(' '.join(a)) for a in row['authors_parsed'] or []} - {''})
    if not authors or not row['title']:
        return 'context'
    abstract = ' '.join((row['abstract'] or '').split()).split(' ', 40)
    if len(abstract) < 41 or len(abstract[-1].split()) < 150:
        return 'answer'
    answer = clean(abstract[-1])[0]
    if window(answer, 150) is None:
        return 'answer'
    cat = row['categories'].split()[0].split('.')[0]
    field = (cat if cat in ('cs','math','stat','q-bio','eess','econ','q-fin') else 'physics_other')
    return dict(qid='ax-'+row['id'], domain=field, title=' '.join(row['title'].split()),
                prefix=' '.join(abstract[:40]), human=answer, date=day, author_keys=authors,
                category=row['categories'].split()[0], license=row['license'])


def old_keys():
    keys = set()
    for ds in ('RAID','HC3'):
        for name in ('calibration','human_test','warm','test','replacements','review'):
            with (OLD/'splits'/f'{ds}-{name}.jsonl').open() as f:
                for r in map(json.loads, f):
                    keys.add(norm(r['title']))
                    if 'cleaned' in r:
                        keys.add(norm(window(r['cleaned'], 150) or r['cleaned']))
    return keys


def build():
    counts, roles, manifest = [], [], []
    old = old_keys()
    used, ids = set(), set()
    for repo in (SE, ARXIV):
        source = 'SE' if repo == SE else 'arXiv'
        authors = set()
        pool = defaultdict(list)
        candidates = []
        folder = DATA / repo.split('/')[-1]
        paths = sorted(folder.rglob('*.parquet'))
        if repo == SE:
            assert {f.parent.name.split('.')[0] for f in paths} == set(SITES)
        assert paths
        for f in paths:
            part = str(f.relative_to(folder))
            stat = Counter()
            for batch in pq.ParquetFile(f).iter_batches(batch_size=1024):
                for row in batch.to_pylist():
                    stat['input'] += 1
                    item = question(row, f.parent.name.split('.')[0]) if repo == SE else article(row)
                    if isinstance(item, str):
                        stat[item] += 1
                        continue
                    stat['eligible'] += 1
                    candidates.append((item,stat))
            counts.append((source,part,stat))
            print(part, dict(stat), flush=True)
        # Resolve overlapping authors in a fixed random order, independent of scores and dates.
        for r, stat in sorted(candidates, key=lambda x: digest('A2-v1|'+x[0]['qid'])):
            keys = {norm(r['title']), norm(window(r['human'],150))}
            if r.get('prefix'):
                keys.add(norm(r['prefix']))
            if keys & old:
                stat['old'] += 1
            elif keys & used or r['qid'] in ids:
                stat['duplicate'] += 1
            elif authors.intersection(r['author_keys']):
                stat['author'] += 1
            else:
                ids.add(r['qid'])
                used.update(keys)
                authors.update(r['author_keys'])
                pool[r['domain']].append(r)
                stat['kept'] += 1
        for domain, group in sorted(pool.items()):
            group.sort(key=lambda r: digest('role-v1|'+r['qid']))
            n = len(group)
            cuts = (0, n//2, 4*n//5, n)
            aggregate = dict(source=source, domain=domain, total=n)
            for role, lo, hi in zip(ROLES, cuts, cuts[1:]):
                aggregate[role] = hi-lo
                rows = group[lo:hi]
                filename = f'{source}-{domain}-{role}.jsonl'
                raw = ''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rows).encode()
                (H/'private'/filename).write_bytes(raw)
                manifest.append(dict(file=filename, sha256=hashlib.sha256(raw).hexdigest(),
                                     revision=REVISIONS[repo], n=hi-lo,
                                     W300=sum(bool(window(r['human'],300)) for r in rows)))
            roles.append(aggregate)
    table(H/'report/external_filter.csv', [dict(source=s,part=p,**c) for s,p,c in counts])
    table(H/'report/external_counts.csv', roles)
    table(H/'report/external_manifest.csv', manifest)


if __name__ == '__main__':
    build()
