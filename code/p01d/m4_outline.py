import re
import sys
import time
import numpy as np
import torch
import generate
from generate import Engine,chat,decode
from whitebox import raw_window
from m2_templates import Pair
from text_ops import seed_for
from common import *
def source(ds,c):
    return {r['qid']:r for p in sorted((OLD/f'generations/test/{ds}/{c}').glob('*.jsonl')) for r in read(p)}
def generator():
    tok=generate.MODEL
    from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(tok)
    eos=json.loads((tok/'generation_config.json').read_text())['eos_token_id']
    engine=Engine('transformers',12288,eos)
    jobs=[]
    for ds in ('RAID','HC3'):
        for c in ('ON100','ON100-B'):
            existing=source(ds,c)
            jobs.extend((c,r,existing[r['qid']]) for r in read(RUN/f'splits/{ds}-S30.jsonl'))
    for stage in ('plan','body'):
        start=time.monotonic()
        for i in range(0,len(jobs),2):
            rows=jobs[i:i+2];paths=[RUN/f"outline/{stage}/{r['qid']}-{c}.json" for c,r,z in rows]
            if all(p.exists() for p in paths):continue
            prompts=[]
            for c,r,z in rows:
                if stage=='plan':
                    length=len(decode(tk,z['think_ids']).split())
                    p=chat(tk,f"Prepare an ordinary writing outline for the following assignment. Give key points and paragraph plans in about {max(1,length)} words.\n\n"+r['user'],False)
                else:
                    plan=json.loads((RUN/f"outline/plan/{r['qid']}-{c}.json").read_text())
                    p=chat(tk,r['user']+'\n\nUse this writing outline:\n'+plan['answer'],False)
                prompts.append(p)
            out=engine.batch(prompts,[seed_for('p01d-plan',stage,r['qid'],c) for c,r,z in rows],8192 if stage=='plan' else 1024)
            for (c,r,z),path,p,(ids,finish) in zip(rows,paths,prompts,out):
                ids=list(ids);ids=ids[:-1] if ids and ids[-1] in eos else ids
                save(path,json.dumps(dict(qid=r['qid'],answer_context_ids=p,answer_ids=ids,answer=decode(tk,ids),natural=finish=='stop',finish_reason=finish)))
            if i==48:profile('M4 '+stage,50,time.monotonic()-start,round(torch.cuda.max_memory_allocated()/2**20),120)
def overlap(tok,ids,a,b):
    text=decode(tok,ids);matches=list(re.finditer(r"\S+",text))
    def words(s):return [w.casefold() for w in s.split()]
    target=words(text);blocked=set();rates={}
    for n in (1,3,5):
        cover=set()
        for side,p in enumerate((a,b)):
            ws=words(p);seqs={tuple(ws[j:j+n]) for j in range(len(ws)-n+1)}
            mark={k for j in range(len(target)-n+1) if tuple(target[j:j+n]) in seqs for k in range(j,j+n)}
            rates[f'prefix{side}_{n}gram']=len(mark)/max(1,len(target))
            cover|=mark
        if n==3:blocked=cover
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    inv={v:k for k,v in bytes_to_unicode().items()}
    ends=np.cumsum([len(piece.encode()) if piece in tok.added_tokens_encoder else len(bytes(inv[ch] for ch in piece)) for piece in tok.convert_ids_to_tokens(ids)])
    assert ends[-1]==len(text.encode())
    starts=np.r_[0,ends[:-1]];keep=np.ones(len(ids),bool)
    for k in blocked:
        m=matches[k];lo=len(text[:m.start()].encode());hi=lo+len(m.group().encode());keep&=~((starts<hi)&(ends>lo))
    return keep[1:],rates
@torch.inference_mode()
def score():
    pair=Pair('Q');tok=pair.tok;start=time.monotonic();count=0
    for ds in ('RAID','HC3'):
        orig=[source(ds,c) for c in ('ON100','ON100-B')]
        for row in read(RUN/f'splits/{ds}-S30.jsonl'):
            q=row['qid'];path=RUN/f'outline/scores/{q}.json';results=[]
            if path.exists():continue
            for kind in ('think','plan'):
                if kind=='think':
                    z=[g[q] for g in orig];texts=[decode(tok,x['think_ids']) for x in z]
                else:
                    paths=[f'{q}-{c}.json' for c in ('ON100','ON100-B')]
                    z=[json.loads((RUN/'outline/body'/p).read_text()) for p in paths]
                    texts=[json.loads((RUN/'outline/plan'/p).read_text())['answer'] for p in paths]
                if not all(x['natural'] for x in z):continue
                for j,x in enumerate(z):
                    ids=raw_window(tok,x,150)
                    if ids is None:continue
                    keep,rates=overlap(tok,ids,*texts)
                    for k,p in enumerate(z):
                        ref,sc,y=pair.forward(p['answer_context_ids'],ids)
                        for mask in (False,True):
                            take=torch.as_tensor(keep if mask else np.ones(len(keep),bool),device=y.device)
                            if not take.any():continue
                            u,v,l=ref[:,take],sc[:,take],y[:,take]
                            stats=pair.stats(u,v,l,seed_for('p01d-M4',q,j))
                            stats['w1']=pair.stat(v,v,l)
                            results.append(dict(kind=kind,answer=j,prefix=k,masked=mask,retained=int(take.sum()),prefix_tokens=len(tok.encode(texts[k],add_special_tokens=False)),**rates,**stats))
                        count+=1
                        if count==50:profile('M4 pair',50,time.monotonic()-start,sum(torch.cuda.max_memory_allocated(i) for i in range(2))//2**20,480)
            save(path,json.dumps(dict(qid=q,dataset=ds,domain=row['domain'],scores=results),allow_nan=False))
if __name__=='__main__':
    try:(generator if sys.argv[1]=='generate' else score)()
    except Exception:
        failed('M4 '+sys.argv[1],'outline 按样本落盘');raise
