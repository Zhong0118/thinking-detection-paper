"""Validate splits and build H1 prompt pairs separately from human answers. No decoding."""
import csv
import json
from collections import defaultdict

import numpy as np
from transformers import AutoTokenizer
from common import MODELS, ROOT, save, sha, table
from g_split import norm,digest
from generate import chat
from prepare import H, old_keys
from smol_audit import prefix
from text_ops import SUFFIX,window


def prompt(r):
    if 'prefix' in r:
        return ('Complete the following research abstract. Return only the continuation, '
                'without repeating the title or the given text.\n\nTitle: '+r['title']+
                '\n\nAbstract: '+r['prefix'])
    return 'Answer the following question.\n\n'+r['title']


def build():
    seen,ids,authors = old_keys(),set(),set()
    tasks = defaultdict(list)
    summary = []
    for row in csv.DictReader((H/'report/external_manifest.csv').open()):
        path = H/'private'/row['file']
        assert sha(path)==row['sha256']
        source = path.name.split('-')[0]
        role = path.stem.split('-')[-1]
        records = list(map(json.loads,path.read_text().splitlines()))
        assert len(records)==int(row['n'])
        for r in records:
            keys = {norm(r['title']),norm(window(r['human'],150))}
            if r.get('prefix'):
                keys.add(norm(r['prefix']))
            assert not keys & seen and r['qid'] not in ids
            ids.add(r['qid'])
            seen.update(keys)
            for author in r['author_keys']:
                assert (source,author) not in authors
                authors.add((source,author))
            if role=='prompt':
                natural = prompt(r)
                tasks[source].append(dict(qid=r['qid'],domain=r['domain'],source=source,
                                          natural=natural,bridge=natural+'\n\n'+SUFFIX))
        lengths = [len(r['human'].split()) for r in records]
        summary.append(dict(file=row['file'],median_words=np.median(lengths),min_words=min(lengths),
                            max_words=max(lengths),open_math=sum(r.get('prefix','').count('$')%2 for r in records)))
    table(H/'report/input_quality.csv',summary)
    for source,rows in tasks.items():
        rows.sort(key=lambda r: digest('order-v1|'+r['qid']))
        path = H/'private'/f'{source}_tasks.jsonl'
        save(path,''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    return tasks


def lengths(tasks):
    for family,path in [('Q',ROOT/'models/p01/Qwen3-8B'),('S',MODELS/'SmolLM3-3B')]:
        tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
        for ds,rows in tasks.items():
            for arm in ('natural','bridge'):
                prompts = []
                for r in rows:
                    pair = [chat(tok,r[arm],on) if family=='Q' else
                            prefix(tok,r[arm],'ON100' if on else 'OFF','default') for on in (False,True)]
                    assert pair[0]!=pair[1]
                    prompts.append(max(map(len,pair)))
                yield dict(source=ds,family=family,arm=arm,n=len(rows),median=np.median(prompts),
                           max=max(prompts),over_4096=sum(x>4096 for x in prompts),
                           tasks_sha256=sha(H/'private'/f'{ds}_tasks.jsonl'))


if __name__=='__main__':
    table(H/'report/prompt_tokens.csv',list(lengths(build())))
