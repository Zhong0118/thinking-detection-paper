import csv
import hashlib
import json
import sys
from common import OLD, ROOT, RUN, REPORT, failed, read, save

INDEX=RUN/'audit/p01_provenance.json'

def collect():
    from transformers import AutoTokenizer
    from generate import chat
    tok=AutoTokenizer.from_pretrained(ROOT/'models/p01/Qwen3-8B',local_files_only=True)
    templates={mode:hashlib.sha256(json.dumps([tok.chat_template,mode!='OFF'],ensure_ascii=False).encode()).hexdigest()
               for mode in ('OFF','ON100','ON100-B','ON25','ON50')}
    ids={}
    wanted=set()
    for ds in ('RAID','HC3'):
        for split in ('test','calibration','human_test','warm'):
            for r in read(OLD/f'splits/{ds}-{split}.jsonl'):
                q=r['qid']
                if ds=='RAID':wanted.add(q)
                else:
                    assert q=='hc3-'+hashlib.sha256(r['title'].encode()).hexdigest()
                    ids[q]=q
        tests={r['qid']:r for r in read(OLD/f'splits/{ds}-test.jsonl')}
        for mode in templates:
            seen=set()
            for p in (OLD/f'generations/test/{ds}/{mode}').glob('*.jsonl'):
                for r in read(p):
                    q=r['qid']
                    assert q not in seen and r['chat_ids']==chat(tok,tests[q]['user'],mode!='OFF')
                    seen.add(q)
            assert seen==set(tests)
    csv.field_size_limit(sys.maxsize)
    with (ROOT/'data/p01/train.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            q='raid-'+row['id']
            if q in wanted:
                assert row['source_id'] and row['model']=='human' and row['attack']=='none'
                ids[q]=row['source_id']
                wanted.remove(q)
                if not wanted:break
    assert not wanted
    save(INDEX,json.dumps(dict(ids=ids,templates=templates),sort_keys=True))

def enrich():
    import pandas as pd
    mapping=json.loads(INDEX.read_text())
    target=RUN/'audit/samples_p01.parquet'
    data=pd.read_parquet(target)
    ids=data.qid.map(mapping['ids'])
    assert ids.notna().all()
    ai=data.generator.ne('human')
    templates=data.condition.map(mapping['templates'])
    assert templates[ai].notna().all() and templates[~ai].isna().all()
    data['source_id']=ids
    data['template_hash']=templates
    tmp=target.with_suffix('.tmp.parquet');data.to_parquet(tmp,index=False)
    check=pd.read_parquet(tmp,columns=['source_id','template_hash'])
    assert check.source_id.equals(ids) and check.template_hash.notna().sum()==ai.sum()
    tmp.replace(target)
    section='## P01 原始输入与加载口径'
    desc=f'统一长表 {len(data):,} 行。RAID 的 source_id 按原始 train.csv 的 id 查回；HC3 采用冻结的去分词题目 SHA-256 标识。已逐条复核两库各 300 题、5 个条件合计 3,000 条生成前缀 token ID。AI 行的 template_hash 为原始模板和 enable_thinking 参数组合的 SHA-256，人写行无生成模板。'
    text=(REPORT/'env_p01d.md').read_text()
    if section not in text:
        save(REPORT/'env_p01d.md',text.rstrip()+'\n\n'+section+'\n\n'+desc+'\n\nP01 D4 两个 Llama tokenizer 的默认 BOS 均为 128000。对 Hello 编码，默认得到 [128000, 9906]，关闭特殊标记得到 [9906]。\n')

if __name__=='__main__':
    try: {'collect':collect,'enrich':enrich}[sys.argv[1]]()
    except Exception:failed('M1 provenance',sys.argv[1]);raise
