"""Read-only interim length and same-question reference audit. No detector scores."""
import json
import re
import unicodedata
from collections import defaultdict

import numpy as np
from common import table
from g_stats import idx
from h1 import H, MODES, PRIMARY, REPORT, WORK
from smol_audit import lines


def grams(text,n=20):
    words = re.findall(r'\w+',unicodedata.normalize('NFKC',text).casefold())
    return {tuple(words[i:i+n]) for i in range(len(words)-n+1)}


def summarize(source,domain,pairs):
    valid = np.array([[r['valid'] for r in pair] for pair in pairs])
    words = np.array([[r['words'] for r in pair] for pair in pairs])
    overlap = np.array([[r['overlap'] for r in pair] for pair in pairs])
    complete = words[valid.all(1)]
    for w in (150,100):
        a,b = (valid & (words>=w)).T
        diff = b.astype(int)-a
        lo,hi = '',''
        if domain=='ALL':
            rng = np.random.default_rng(20261213)
            labels = [a['domain'] for a,b in pairs]
            d = np.concatenate([diff[idx(labels,100,rng,False)].mean(1) for _ in range(50)])
            lo,hi = np.quantile(d,[.025,.975])
        yield dict(source=source,domain=domain,window=w,n=len(a),valid_pairs=len(complete),
                   off=int(a.sum()),on=int(b.sum()),both=int((a&b).sum()),
                   only_off=int((a&~b).sum()),only_on=int((~a&b).sum()),neither=int((~a&~b).sum()),
                   delta=diff.mean(),low=lo,high=hi,median_off=np.median(complete[:,0]),
                   median_on=np.median(complete[:,1]),median_change=np.median(complete[:,1]-complete[:,0]),
                   shorter_on=int((complete[:,1]<complete[:,0]).sum()),
                   overlap_off=int((overlap[:,0]&valid[:,0]).sum()),overlap_on=int((overlap[:,1]&valid[:,1]).sum()))


def audit():
    status = json.loads((REPORT/f'{PRIMARY}_progress.json').read_text())
    ref = {r['qid']:r for p in (H/'private').glob('*-prompt.jsonl') for r in lines(p)}
    groups = defaultdict(list)
    seen = set()
    for path in sorted((WORK/PRIMARY).glob('*.json')):
        if len(seen)==status['pairs']:
            break
        outputs = json.loads(path.read_text())['outputs']
        for a,b in zip(outputs[::2],outputs[1::2],strict=True):
            q = a['qid']
            assert q==b['qid'] and q not in seen and (a['mode'],b['mode'])==MODES
            seen.add(q)
            human = ref[q]
            chunks = grams(human['human']) - grams(human['title']) - grams(human.get('prefix',''))
            for r in (a,b):
                r['overlap'] = not chunks.isdisjoint(grams(r['text']))
                del r['generated_ids'],r['answer'],r['text']
            for d in ('ALL',a['domain']):
                groups[a['source'],d].append((a,b))
    assert len(seen)==status['pairs']
    rows = [r for (s,d),pairs in sorted(groups.items()) for r in summarize(s,d,pairs)]
    for r in rows:
        assert r['both']+r['only_on']+r['only_off']+r['neither']==r['n']
        if r['domain']=='ALL':
            print(r)
            if r['window']==150:
                assert r['both']==status['counts'][r['source']+'_pairs']['eligible']
    table(REPORT/f'coverage_audit_{len(seen)}.csv',rows)


if __name__=='__main__':
    audit()
