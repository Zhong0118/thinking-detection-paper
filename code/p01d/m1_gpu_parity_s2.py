import sys
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoModelForSequenceClassification,AutoTokenizer
from scipy.stats import spearmanr,kendalltau
from deploy import corpus
from whitebox import logits
from generate import chat
from m2_templates import Pair
from text_ops import seed_for
from common import *
@torch.inference_mode()
def s2():
    p=ROOT/'models/p01/dactyl-modernbert-base-finetuned'
    tok=AutoTokenizer.from_pretrained(p)
    model=AutoModelForSequenceClassification.from_pretrained(p,torch_dtype='auto').cuda().eval()
    assert next(model.parameters()).dtype==torch.float32
    def forward(texts,n,padding):
        enc=tok(texts,return_tensors='pt',truncation=True,max_length=n,padding=padding,return_token_type_ids=False).to('cuda')
        return model(**enc).logits.flatten().tolist()
    for ds in ('RAID','HC3'):
        items=corpus(ds,'main',('W150','W300','full'),('calibration','human_test','OFF','ON100','ON50','ON25'))
        prev={(r['qid'],r['condition'],r['window']):r['score'] for p in (OLD/f'scores/main/{ds}/S2').glob('*.jsonl') for r in read(p)}
        sample=[r['text'] for r in items[:200]]
        b=np.array([v for i in range(0,200,16) for v in forward(sample[i:i+16],512,True)])
        a=np.array([forward([x],512,True)[0] for x in sample])
        error=np.max(abs(a-b));batch=1 if error>1e-3 else 16
        save(RUN/f'audit/s2_parity_{ds}.json',json.dumps(dict(max_error=error,batch=batch,dtype='float32',head=str(model.classifier))))
        for n in (512,2048):
            pool=[r for r in items if n==512 or r['window']!='W150']
            start=time.monotonic()
            for i in range(0,len(pool),50):
                path=RUN/f'scores/S2/{ds}/{n}/{i}.jsonl'
                if path.exists():continue
                group=pool[i:i+50];out=[]
                for j in range(0,len(group),batch):
                    z=group[j:j+batch];txt=[r['text'] for r in z]
                    vals=forward(txt,n,True);lengths=tok(txt,verbose=False)['input_ids']
                    for r,val,ids in zip(z,vals,lengths):
                        fp32=torch.tensor(val).sigmoid().item()
                        out.append({**{k:v for k,v in r.items() if k!='text'},'raw':val,'fp32':fp32,'fp64':1/(1+np.exp(-float(val))),'S0':prev[r['qid'],r['condition'],r['window']],'length':len(ids),'truncated':len(ids)>n})
                save(path,''.join(json.dumps(r)+'\n' for r in out))
                if i==0:profile(f'S2 {ds} {n}',len(group),time.monotonic()-start,torch.cuda.max_memory_allocated()//2**20,len(pool))
            expected={(r['condition'],r['qid'],r['window']) for r in pool}
            loaded=[r for path in (RUN/f'scores/S2/{ds}/{n}').glob('*.jsonl') for r in read(path)]
            actual={(r['condition'],r['qid'],r['window']) for r in loaded}
            assert len(loaded)==len(expected) and actual==expected
    save(RUN/'completed/S2','validated\n')
@torch.inference_mode()
def parity(f):
    pair=Pair(f)
    from method.core.compute import get_sampling_discrepancy
    from method.core.agg_strategy import token_level_sample_ll_mul
    pool=corpus('HC3','main',['W150'],['OFF','ON100'])
    sample=[r for c in ('OFF','ON100') for r in [x for x in pool if x['condition']==c][:25]]
    result=[]
    for r in sample:
        ids=pair.tok.encode(r['text'],add_special_tokens=False);y=torch.tensor([ids[1:]],device=pair.models[1].device)
        lp=[m(input_ids=torch.tensor([ids],device=m.device),use_cache=False).logits[:,:-1].to(y.device).float() for m in pair.models]
        seed=seed_for('p01d-parity',r['qid'],r['condition']);torch.manual_seed(seed)
        official=get_sampling_discrepancy(None,lp[0],lp[0],lp[1],y,y,0.,token_level_sample_ll_mul)
        value=pair.stats(*pair.forward([],ids),seed)['lapd']
        result.append(dict(qid=r['qid'],condition=r['condition'],official=official,custom=value))
    table(RUN/f'audit/parity_{f}.csv',result)
    x,y=(np.array([r[k] for r in result]) for k in ('official','custom'))
    tau=np.quantile(x,.99)
    save(REPORT/f'parity_{f}.md',f'{f} n=50 max_abs={max(abs(x-y))} Spearman={spearmanr(x,y).statistic} Kendall={kendalltau(x,y).statistic} flips_at_sample_p99={sum((x>tau)!=(y>tau))} OFF-ON={x[:25].mean()-x[25:].mean()},{y[:25].mean()-y[25:].mean()}\n')

@torch.inference_mode()
def mask():
    path=ROOT/'models/p01/Qwen3-8B'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},local_files_only=True).eval()
    assert next(m.parameters()).dtype==torch.bfloat16
    from whitebox import raw_window
    from m4_outline import source
    a,b=source('HC3','ON100'),source('HC3','ON100-B')
    prompts={r['qid']:r for r in read(OLD/'splits/HC3-test.jsonl')}
    records=[]
    for q in sorted(a)[:10]:
        r=a[q];ids=raw_window(tok,r,150)
        donor=min((z for z in a.values() if z['qid']!=q),key=lambda z:(abs(z['think_tokens']-r['think_tokens']),z['qid']))
        ps=[[],chat(tok,prompts[q]['user'],False),r['answer_context_ids'],r['chat_ids']+donor['answer_context_ids'][len(donor['chat_ids']):],b[q]['answer_context_ids']]
        for k,p in enumerate(ps):
            target=torch.tensor(ids[1:],device=m.device)
            idx=torch.arange(len(ids)-1,device=m.device)
            hidden=m.model(input_ids=torch.tensor([p+ids[:-1]],device=m.device),use_cache=False).last_hidden_state[0]
            full=m.lm_head(hidden[len(p)+idx]);lp=full.float().log_softmax(-1)[idx,target]
            out=logits(m,p,ids)[0].float().log_softmax(-1)[idx,target]
            err=float(abs(lp-out).max());records.append(dict(qid=q,context=k,input_ids=p+ids[:-1],start=len(p),targets=ids[1:],logits_index=(len(p)+idx).tolist(),max_error=err))
            del full
    assert len(records)==50
    worst=max(r['max_error'] for r in records)
    assert worst<1e-4, f'Qwen token alignment max error {worst:.8g}'
    save(RUN/'audit/mask.jsonl',''.join(json.dumps(r)+'\n' for r in records))
if __name__=='__main__':
    try:
        if sys.argv[1]=='S2':run_once(RUN/'completed/S2',s2)
        elif sys.argv[1]=='mask':run_once(RUN/'audit/mask.jsonl',mask)
        else:parity(sys.argv[1])
    except Exception:
        failed('M1d '+sys.argv[1],'audit/scores 分块落盘');raise
