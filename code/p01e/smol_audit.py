"""P01e SmolLM3. Read old Smol LM generations, or run only paired warm diagnostics.

The subgroup variable is observed after assignment. Never use it to select the
A1 primary sample. A visible token is not evidence of unobservable cognition.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
import numpy as np

DATASETS = ('RAID', 'HC3')
MODES = ('OFF', 'ON100')
TEMPLATES = ('neutral', 'default')
CLASSES = ('empty', 'whitespace', 'special_control', 'punctuation_symbol', 'short_text', 'long_text')
FROZEN = '10 December 2026'
SYSTEM = 'You are a helpful assistant.'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**22), b''):
            h.update(chunk)
    return h.hexdigest()


def lines(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf8') as f:
        f.write(data)
        tmp = Path(f.name)
    tmp.replace(path)


def dump(path, data):
    atomic(path, json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n')


def table(path, rows):
    buf = io.StringIO()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buf.getvalue())


def classify(tok, ids):
    """Length bins are sensitivity measures, never a validity requirement."""
    if not ids:
        return 'empty'
    def decode(skip):
        return tok.decode(ids, skip_special_tokens=skip, clean_up_tokenization_spaces=False)
    if not decode(False).strip():
        return 'whitespace'
    s = re.sub(r'</?think>', '', decode(True), flags=re.IGNORECASE)
    s = ''.join(c for c in s if not unicodedata.category(c).startswith('C')).strip()
    if not s:
        return 'special_control'
    if not any(c.isalnum() for c in s):
        return 'punctuation_symbol'
    return 'short_text' if len(ids) <= 10 else 'long_text'


def freeze(template):
    token = 'strftime_now("%d %B %Y")'
    check(template.count(token) == 1, 'Unexpected date field in Smol template')
    return template.replace(token, json.dumps(FROZEN))


def prefix(tok, user, mode, arm):
    check(mode in MODES and arm in TEMPLATES, 'Unexpected arm or mode')
    messages = [dict(role='user', content=user)]
    if arm == 'neutral':
        messages.insert(0, dict(role='system', content=SYSTEM))
    ids = tok.apply_chat_template(messages, chat_template=freeze(tok.chat_template),
        tokenize=True, add_generation_prompt=True, enable_thinking=mode == 'ON100')
    if isinstance(ids, dict) or hasattr(ids, 'keys'):
        ids = ids['input_ids']
    check(isinstance(ids, list) and ids and isinstance(ids[0], int), 'Unexpected tokenizer output')
    return ids


def check_paths(base, out, work):
    base, out, work = [p.resolve() for p in (base, out, work)]
    check(out != work and out not in work.parents and work not in out.parents,
          'Use disjoint report and private paths')
    for path in (out, work):
        check(base in path.parents, 'Smol outputs must be under --base')
        check((base / 'runs') in path.parents and
              path.relative_to(base / 'runs').parts[0].lower().startswith('p01e'),
              'Use a fresh runs/P01e* output tree')


def read_split(base):
    def load(p):
        return list(lines(p))
    d = base / 'runs/P01d'
    split = {'warm': [], 'test': []}
    frozen = (d / 'report/frozen_prompts.md').read_text(encoding='utf8')
    for ds in DATASETS:
        p = d / f'splits/{ds}-S60.jsonl'
        check(f'{p.name} {digest(p)}' in frozen, 'S60 content drift')
        formal = load(p)
        warm = load(base / f'runs/P01/splits/{ds}-warm.jsonl')[:6]
        check(len(formal) == 60 and len(warm) == 6 and
              all(r['dataset'] == ds for r in warm + formal), 'Unexpected sample')
        split['warm'].extend(warm)
        split['test'].extend(formal)
    qids = [r['qid'] for v in split.values() for r in v]
    check(len(set(qids)) == len(qids) and all(re.fullmatch(r'[a-zA-Z0-9_-]+', q) for q in qids),
          'Bad or overlapping qids')
    return split


def verify_record(gen, tok, eos, raw, r, mode, arm, phase):
    from text_ops import clean, window, seed_for
    chat = prefix(tok, r['user'], mode, arm)
    check(raw['template_hash'] == sha(freeze(tok.chat_template).encode()) and
          raw['seed'] == seed_for('p01d-smol', r['qid'], mode), 'Source template/seed changed')
    parsed = gen.unpack(tok, r, mode, (chat, chat, []), None,
                        raw['generated_ids'], raw['finish_reason'], eos)
    for key in ('qid', 'domain', 'dataset', 'condition', 'chat_ids', 'think_ids', 'think_tokens',
                'answer_ids', 'answer_context_ids', 'answer', 'natural', 'raw_output', 'opening_ids', 'answer_tokens'):
        check(raw[key] == parsed[key], f'Smol raw mismatch on field {key}')
    ids = raw['think_ids']
    label = classify(tok, ids)
    answer = parsed['answer']
    trace = gen.decode(tok, ids)
    markers = any(x in answer for x in ('<think>', '</think>'))
    # Count generated delimiters independently of an OFF block inserted by the template.
    emitted = gen.decode(tok, raw['generated_ids'])
    has_open = emitted.lstrip().startswith('<think>')
    has_close = '</think>' in emitted
    framed = has_open and emitted.count('<think>') == 1 and emitted.count('</think>') == 1
    return dict(qid=r['qid'], dataset=r['dataset'], phase=phase, arm=arm, mode=mode,
                tokens=len(ids), kind=label, textual=label in ('short_text','long_text'),
                nonblank=bool(trace.strip()), legacy_nonempty=bool(ids), natural=bool(parsed['natural']),
                w150=bool(parsed['natural'] and window(clean(answer)[0],150) is not None),
                generated_open=has_open, generated_close=has_close,
                answer_markers=markers, valid_trace=bool(framed and label in ('short_text','long_text')
                and parsed['natural'] and not markers and '<think>' not in trace and '</think>' not in trace))


def summarize(records, cohort):
    result = []
    for phase, arm, mode in sorted({(x['phase'], x['arm'], x['mode']) for x in records}):
        for ds in (*DATASETS, 'all'):
            v = [x for x in records if (x['phase'], x['arm'], x['mode']) == (phase, arm, mode)
                 and ds in (x['dataset'], 'all')]
            if not v:
                continue
            n = len(v)
            counts = Counter(x['kind'] for x in v)
            z = np.array([x['tokens'] for x in v])
            result.append(dict(cohort=cohort, phase=phase, arm=arm, dataset=ds, mode=mode, n=n,
                **{k:counts[k] for k in CLASSES},
                **{k:sum(int(x[k]) for x in v) for k in ('legacy_nonempty','nonblank','textual',
                                                         'natural','w150','generated_open','generated_close','answer_markers','valid_trace')},
                valid_trace_rate=sum(int(x['valid_trace']) for x in v)/n,
                token_eq_1=int((z==1).sum()), token_gt_10=int((z>10).sum()),
                q25=float(np.quantile(z,.25)), median=float(np.median(z)), q75=float(np.quantile(z,.75))))
    return result


def shared_qids(report, ds, all_q):
    """Use every M3 cell's actual exclusion list, not only a single S row."""
    with (report/'m3_valid.csv').open(encoding='utf8', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['dataset']==ds]
    cells = {(s,c,g,m) for s in 'QSL' for c in ('P0','P1a','P1b')
             if not (s=='L' and c=='P1b') for g in 'QS' for m in MODES}
    check(len(rows)==len(cells) and cells=={tuple(r[k] for k in ('scorer','context','generator','mode'))
                                           for r in rows}, 'Incomplete M3 exclusion ledger')
    common = set(all_q)
    for row in rows:
        excluded = set(json.loads(row['excluded']))
        check(excluded <= all_q and int(row['n'])==len(all_q)-len(excluded), 'Invalid exclusion list')
        common -= excluded
    check(len(common)=={'RAID':59,'HC3':60}[ds],'Frozen common sample changed')
    return common


def history(d, ds, all_q, common):
    with (d/'report/m3_cross_matrix.csv').open(encoding='utf8', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['dataset']==ds and r['context']=='P1a'
                and r['algorithm']=='lapd' and float(r['target'])==.01 and r['generator']=='S']
    check(len(rows)==3 and {r['scorer'] for r in rows}==set('QSL'), 'Missing thresholds')
    fprs, calls = {}, {}
    for r in rows:
        s = r['scorer']
        cut = float(r['threshold'])
        check(math.isfinite(cut) and int(r['common'])==len(common), 'Invalid threshold or n')
        fprs[s] = float(r['held_fpr'])
        cell = {}
        for path in sorted((d/f'scores/smolgen/{s}/{ds}/P1a').glob('*.jsonl')):
            for v in lines(path):
                k = (v['qid'], v['condition'])
                check(k not in cell and math.isfinite(v['lapd']), 'Duplicate or invalid score')
                cell[k] = int(v['lapd']>cut)
        check(set(cell)=={(q,m) for q in all_q for m in MODES},'Incomplete S→scorer scores')
        for m in MODES:
            rate = sum(cell[q,m] for q in common)/len(common)
            check(math.isclose(rate, float(r['off' if m=='OFF' else 'on']), abs_tol=1e-9),
                  'Frozen S-row TPR mismatch')
        calls[s] = cell
    return calls, fprs


def subgroup_rows(ds, label, ids, traces, calls, fprs):
    """The assigned cohort is retained, all splits below it are descriptive only."""
    groups = {'all': ids, 'textual': {q for q in ids if traces[q]['textual']},
              'not_textual': {q for q in ids if not traces[q]['textual']},
              'valid_trace': {q for q in ids if traces[q]['valid_trace']},
              'not_valid_trace': {q for q in ids if not traces[q]['valid_trace']},
              'whitespace': {q for q in ids if traces[q]['kind']=='whitespace'},
              'tokens_0_1': {q for q in ids if traces[q]['tokens']<=1},
              'tokens_2_10': {q for q in ids if 2<=traces[q]['tokens']<=10},
              'tokens_gt_10': {q for q in ids if traces[q]['tokens']>10}}
    out = []
    for name, qs in groups.items():
        n = len(qs)
        row = dict(dataset=ds, cohort=label, group=name, n=n, descriptive_only=True,
                   algorithm='lapd', context='P1a', target=.01)
        net = {}
        for s, y in calls.items():
            counts = Counter((y[q,'OFF'], y[q,'ON100']) for q in qs)
            row[f'{s}_held_fpr'] = fprs[s]
            for a in (0,1):
                for b in (0,1):
                    row[f'{s}_n{a}{b}'] = counts[a,b]
            net[s] = counts[0,1]-counts[1,0]
            row[f'{s}_off'] = (counts[1,0]+counts[1,1])/n if n else None
            row[f'{s}_on'] = (counts[0,1]+counts[1,1])/n if n else None
            row[f'{s}_delta_pp'] = 100*net[s]/n if n else None
        for other in 'QL':
            row[f'S_minus_{other}_pp'] = 100*(net['S']-net[other])/n if n else None
        out.append(row)
    return out


def audit(base, work, out, tok, eos, gen, split):
    d = base/'runs/P01d'
    records = []
    raw_hashes = {}
    for phase, src in split.items():
        for r in src:
            for m in MODES:
                p = d/f"generations/{phase}/{m}/{r['qid']}.json"
                payload = p.read_bytes()
                raw_hashes[str(p.relative_to(d))] = sha(payload)
                x = json.loads(payload)
                records.append(verify_record(gen,tok,eos,x,r,m,'neutral',phase))
    dump(work/'smol/trace_private.json',records)
    dump(work/'smol/hashes_private.json',raw_hashes)
    rows = summarize(records, 'all_assigned')
    table(out/'smol_trace.csv',rows)  # independent diagnostic even when score ledger is missing
    all_common, effects = set(), []
    for ds in DATASETS:
        sel = {x['qid']:x for x in records
               if x['phase']=='test' and x['mode']=='ON100' and x['dataset']==ds}
        ids = set(sel)
        common = shared_qids(d/'report',ds,ids)
        calls, fprs = history(d,ds,ids,common)
        for cohort, subset in [('S60',ids),('M3_common',common)]:
            effects.extend(subgroup_rows(ds,cohort,subset,sel,calls,fprs))
        all_common.update(common)
    rows.extend(summarize([x for x in records if x['qid'] in all_common], 'M3_common'))
    table(out/'smol_trace.csv',rows)
    table(out/'smol_subgroups.csv',effects)
    return dict(original_records=len(records), common_questions=len(all_common),
                generations_sha256=sha(json.dumps(raw_hashes,sort_keys=True).encode()),
                score_table_sha256=digest(d/'report/m3_cross_matrix.csv'),
                exclusions_sha256=digest(d/'report/m3_valid.csv'))


def paired_warm(records):
    rows = []
    for ds in (*DATASETS, 'all'):
        for m in MODES:
            q = {(x['qid'],x['arm']):x for x in records if x['mode']==m and ds in ('all',x['dataset'])}
            ids = sorted({k[0] for k in q})
            check(len(q)==2*len(ids) and ids, 'Incomplete warm contrast')
            for k in ('valid_trace','textual','natural','w150','answer_markers'):
                ct = Counter(tuple(int(q[i,a][k]) for a in TEMPLATES) for i in ids)
                rows.append(dict(dataset=ds, mode=m, metric=k, n=len(ids), neutral0_default0=ct[0,0],
                                 neutral0_default1=ct[0,1], neutral1_default0=ct[1,0], neutral1_default1=ct[1,1],
                                 default_minus_neutral_pp=100*(ct[0,1]-ct[1,0])/len(ids)))
    return rows


def warm(base, work, out, tok, eos, gen, split):
    import torch
    import transformers
    from text_ops import seed_for
    check(len(os.environ.get('CUDA_VISIBLE_DEVICES','').split(','))==1
          and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),
          'Require exactly one explicitly visible BF16 GPU for warm')
    check(os.environ.get('CUDA_VISIBLE_DEVICES','').strip(), 'Missing CUDA_VISIBLE_DEVICES')
    for m in MODES:
        ps = [prefix(tok, 'Write a helpful response.', m, a) for a in TEMPLATES]
        check(ps[0]!=ps[1], 'Arm templates accidentally identical')
        for p in ps:
            check('Reasoning Mode: '+('/think' if m=='ON100' else '/no_think') in gen.decode(tok,p)
                  and FROZEN in gen.decode(tok,p), 'Unexpected mode field or date')
    model = gen.MODEL
    weights = sorted(model.glob('*.safetensors'))
    check(weights,'No local weights')
    contract = dict(scripts={Path(f).name:digest(Path(f)) for f in
                    (__file__,gen.__file__,str(Path(gen.__file__).with_name('text_ops.py')))},
                    model={p.name:digest(p) for p in sorted(model.iterdir()) if p.is_file() and
                           p.suffix in ('.safetensors','.json','.txt','.jinja','.model')},
                    torch=str(torch.__version__), transformers=str(transformers.__version__),
                    gpu=torch.cuda.get_device_name(0), template_sha256=sha(freeze(tok.chat_template).encode()),
                    dtype='BF16', seed='p01d-smol/qid/mode', phase='warm', n=12, batch=4,
                    warm_sha256=sha(json.dumps(split['warm'],sort_keys=True).encode()))
    key=sha(json.dumps(contract,sort_keys=True).encode())
    folder=work/'smol/warm'/key
    dump(folder/'contract.json',contract)
    engine=None
    records=[]
    for arm in TEMPLATES:
        for m in MODES:
            for i in range(0,12,4):
                batch=split['warm'][i:i+4]
                ps=[prefix(tok,r['user'],m,arm) for r in batch]
                seeds=[seed_for('p01d-smol',r['qid'],m) for r in batch]
                p=folder/f'{arm}_{m}_{i}.json'
                if not p.exists():
                    if engine is None:
                        engine=gen.Engine('transformers',12288,eos)
                        check(next(engine.model.parameters()).dtype==torch.bfloat16,'Unexpected precision')
                        if engine.model.generation_config.pad_token_id is None:
                            engine.model.generation_config.pad_token_id=eos[0]
                    raw=[]
                    responses=engine.batch(ps,seeds,8192 if m=='ON100' else 1024)
                    for r,prompt,seed,resp in zip(batch,ps,seeds,responses,strict=True):
                        item=gen.unpack(tok,r,m,(prompt,prompt,[]),None,*resp,eos)
                        item.update(seed=seed,template_hash=contract['template_sha256'])
                        raw.append(item)
                    dump(p,dict(contract_key=key,arm=arm,mode=m,items=raw,
                                item_hash=sha(json.dumps(raw,sort_keys=True).encode())))
                cached=json.loads(p.read_text(encoding='utf8'))
                check((cached['contract_key'],cached['arm'],cached['mode'])==(key,arm,m),'Bad cache contract')
                check(cached['item_hash']==sha(json.dumps(cached['items'],sort_keys=True).encode()),
                      'Corrupt warm batch')
                for r,row in zip(batch,cached['items'],strict=True):
                    records.append(verify_record(gen,tok,eos,row,r,m,arm,'warm'))
    check(len(records)==48,'Warm sample count changed')
    table(out/'smol_warm.csv',summarize(records,'warm_only'))
    table(out/'smol_warm_pairs.csv',paired_warm(records))
    return dict(contract=contract,key=key,records=len(records),peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('base','out','work'):
        ap.add_argument('--'+k,required=True,type=Path)
    ap.add_argument('--stage',choices=('audit','warm'),required=True)
    args=ap.parse_args()
    base,out,work=[p.resolve() for p in (args.base,args.out,args.work)]
    check_paths(base,out,work)
    os.environ.update(BASE_DIR=str(base),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if args.stage=='audit':
        os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'p01'))
    import generate as gen
    from transformers import AutoTokenizer
    gen.MODEL=base/'models/p01d/SmolLM3-3B'
    start=time.monotonic()
    tok=AutoTokenizer.from_pretrained(gen.MODEL,local_files_only=True)
    eos=json.loads((gen.MODEL/'generation_config.json').read_text(encoding='utf8'))['eos_token_id']
    eos=[eos] if isinstance(eos,int) else eos
    manifest=(audit if args.stage=='audit' else warm)(base,work,out,tok,eos,gen,read_split(base))
    manifest.update(elapsed_seconds=round(time.monotonic()-start,3),date=FROZEN,
                    template_sha256=sha(freeze(tok.chat_template).encode()), stage=args.stage,
                    note='Observed text is descriptive. No post-treatment filtering of primary A1.')
    dump(out/f'smol_{args.stage}_manifest.json',manifest)


if __name__=='__main__':
    main()
