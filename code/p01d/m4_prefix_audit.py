from common import *
import numpy as np
from transformers import AutoTokenizer
from m4_outline import source, overlap
from whitebox import raw_window
from generate import decode


def audit():
    tok=AutoTokenizer.from_pretrained(ROOT/'models/p01/Qwen3-8B',local_files_only=True)
    rows=[]
    for ds in ('RAID','HC3'):
        frozen=read(RUN/f'splits/{ds}-S30.jsonl')
        for mode in ('ON100','ON100-B'):
            old=source(ds,mode)
            for prompt in frozen:
                q=prompt['qid']
                stem=f'{q}-{mode}.json'
                plan=json.loads((RUN/'outline/plan'/stem).read_text())
                body=json.loads((RUN/'outline/body'/stem).read_text())
                assert plan['qid']==body['qid']==q
                for kind,record,prefix in [('think',old[q],old[q]['think_ids']),('plan',body,plan['answer_ids'])]:
                    assert decode(tok,record['answer_ids'])==record['answer']
                    ids=raw_window(tok,record,150)
                    r=dict(dataset=ds,qid=q,domain=prompt['domain'],sample=mode,kind=kind,prefix_tokens=len(prefix),natural=record['natural'],W150=ids is not None)
                    if ids:
                        text=decode(tok,prefix)
                        _,rates=overlap(tok,ids,text,'')
                        for n in (1,3,5):
                            r[f'overlap_{n}gram']=rates[f'prefix0_{n}gram']
                    rows.append(r)
    assert len(rows)==len({(r['dataset'],r['qid'],r['sample'],r['kind']) for r in rows})==240
    table(RUN/'outline/prefix_audit.csv',rows)
    out=[]
    for ds in ('RAID','HC3','all'):
        for mode in ('ON100','ON100-B'):
            for kind in ('plan','think'):
                subset=[r for r in rows if (ds=='all' or ds==r['dataset']) and kind==r['kind'] and mode==r['sample']]
                valid=[r for r in subset if r['natural'] and r['W150']]
                s=dict(dataset=ds,sample=mode,kind=kind,n=len(subset),eligible=len(valid))
                for key in ('prefix_tokens','overlap_1gram','overlap_3gram','overlap_5gram'):
                    pool=subset if key=='prefix_tokens' else valid
                    if pool:
                        for label,value in zip(('q25','median','q75'),np.quantile([r[key] for r in pool],[.25,.5,.75])):
                            s[f'{key}_{label}']=value
                out.append(s)
    table(REPORT/'m4_prefix_lengths_and_overlap.csv',out)

if __name__=='__main__':
    try:audit()
    except Exception:failed('M4 prefix audit','outline/plan, outline/body');raise
