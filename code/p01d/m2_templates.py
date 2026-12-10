import sys
import time
import torch
import numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
from whitebox import logits
from deploy import fast_stat
from text_ops import window,clean,seed_for,SUFFIX
from m3a_gen_smollm3 import prefix as smol_prefix,template as smol_template
from common import *
sys.path.insert(0,str(ROOT/'third_party/LAPD'))
from method.core.compute import get_sampling_discrepancy
from method.core.agg_strategy import token_level_sample_ll_mul
FAMILIES={'Q':('Qwen3-8B-Base','Qwen3-8B'),'L':('Meta-Llama-3-8B','Meta-Llama-3-8B-Instruct'),'S':('SmolLM3-3B-Base','SmolLM3-3B')}
GENERIC='Write a helpful response.'
def render_prefix(f,tok,k,user,other=''):
    if k=='P0':return []
    assert f!='L' or k=='P1a'
    ask={'P1a':GENERIC,'P1b':GENERIC,'P2':other.removesuffix(SUFFIX).strip(),'P3a':user.removesuffix(SUFFIX).strip(),'P3d':SUFFIX,'P3b':user}[k]
    if f=='S':return smol_prefix(tok,ask,k=='P1a')
    return tok.apply_chat_template([{'role':'user','content':ask}],enable_thinking=k=='P1a',add_generation_prompt=True,tokenize=True)

class Pair:
    def __init__(self,f):
        self.f=f
        paths=[(MODELS if f=='S' else ROOT/'models/p01')/n for n in FAMILIES[f]]
        self.tok=AutoTokenizer.from_pretrained(paths[1])
        self.bt=AutoTokenizer.from_pretrained(paths[0])
        self.models=[AutoModelForCausalLM.from_pretrained(p,torch_dtype=torch.bfloat16,device_map={'':f'cuda:{0 if f=="S" else i}'},local_files_only=True).eval() for i,p in enumerate(paths)]
        assert all(next(m.parameters()).dtype==torch.bfloat16 for m in self.models)
        self.stat=fast_stat()
    def prefix(self,k,user,other=''):
        return render_prefix(self.f,self.tok,k,user,other)
    def forward(self,p,ids,asymmetric=False):
        ref=logits(self.models[0],[] if asymmetric else p,ids).to(self.models[1].device).float()
        x=logits(self.models[1],p,ids).float()
        return ref,x,torch.tensor([ids[1:]],device=x.device)
    def stats(self,ref,x,y,seed):
        torch.manual_seed(seed)
        return dict(lapd=get_sampling_discrepancy(None,ref,ref,x,y,y,0.,token_level_sample_ll_mul),fast=self.stat(ref,x,y))
def corpus(ds,scope):
    test=read(OLD/f'splits/{ds}-test.jsonl')
    people=[(c,r,r['cleaned']) for c in ('calibration','human_test') for r in read(OLD/f'splits/{ds}-{c}.jsonl')]
    by={r['qid']:r for r in test}
    selected={r['qid'] for r in read(RUN/f'splits/{ds}-S60.jsonl')}
    if scope=='smolgen':
        return [(c,by[x['qid']],clean(x['answer'])[0]) for c in ('OFF','ON100') for p in sorted((RUN/f'generations/test/{c}').glob('*.json')) if (x:=json.loads(p.read_text()))['qid'] in selected and x['natural']]
    return people+[(c,by[x['qid']],clean(x['answer'])[0]) for c in ('OFF','ON100') for p in sorted((OLD/f'generations/test/{ds}/{c}').glob('*.jsonl')) for x in read(p) if x['natural'] and (scope!='matrix' or x['qid'] in selected)]
def audit_templates():
    user=read(OLD/'splits/HC3-test.jsonl')[0]['user']
    docs=[]
    for f in ('Q','L','S'):
        folder=(MODELS if f=='S' else ROOT/'models/p01')/FAMILIES[f][1]
        tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        ks=['P0','P1a']+([] if f=='L' else ['P1b'])
        if f=='Q':ks+=['P2','P3a','P3d','P3b']
        audit=[FAMILIES[f][1]]
        for k in ks:
            ids=render_prefix(f,tok,k,user,'An unrelated question.')
            rendered=tok.decode(ids)
            if k=='P1a':assert '<think>\n\n</think>' not in rendered
            if k=='P1b':assert '<think>\n\n</think>' in rendered
            audit.append(k+'\n'+rendered+'\n'+json.dumps(dict(ids=ids,answer_start=len(ids),first_scored_answer_token_index=len(ids)+1)))
        doc='\n\n'.join(audit);docs.append(doc);save(REPORT/f'template_{f}.md',doc)
    save(REPORT/'template_audit.md','\n\n'.join(docs))

@torch.inference_mode()
def run(f,scope):
    if f in ("Q","L"):
        from score_contract import check
        check(f,scope)
    pair=Pair(f)
    use_lapd=(scope=='base' or json.loads((REPORT/'primary_algorithm.json').read_text())['primary']=='lapd')
    def statistics(p,ids,seed,asymmetric=False):
        ref,x,y=pair.forward(p,ids,asymmetric)
        return pair.stats(ref,x,y,seed) if use_lapd else dict(fast=pair.stat(ref,x,y))
    ks=['P0','P1a']+([] if f=='L' else ['P1b'])
    if f=='Q' and scope=='base':ks+=['P2','P3a','P3d','P3b']
    for ds in ('RAID','HC3'):
        source=corpus(ds,scope)
        if scope=='smolgen':assert source and len(list((RUN/'generations/test/OFF').glob('*.json')))==120
        prompts={r['qid']:r['user'] for c,r,t in source}
        asym_ids=set()
        if scope=='base':
            by_mode=[{r['qid'] for c,r,t in source if c==mode and window(t,150) is not None}
                     for mode in ('OFF','ON100')]
            asym_ids=set(sorted(by_mode[0]&by_mode[1])[:25])
            assert len(asym_ids)==25
        wrong={}
        if 'P2' in ks:
            ordered=sorted(prompts)
            for i,q in enumerate(ordered):
                for offset in range(1,len(ordered)):
                    other=prompts[ordered[(i+offset)%len(ordered)]]
                    if other!=prompts[q]:
                        wrong[q]=other
                        break
                else:raise ValueError('P2 needs a different question')
        for k in ks:
            dest=RUN/f'scores/{scope}/{f}/{ds}/{k}';dest.mkdir(parents=True,exist_ok=True)
            start=time.monotonic()
            for i in range(0,len(source),50):
                path=dest/f'{i:05}.jsonl'
                if path.exists():continue
                chunk=[]
                for j,(c,r,txt) in enumerate(source[i:i+50]):
                    q=r['qid'];w=window(txt,150)
                    if not w:continue
                    ids=pair.tok.encode(w,add_special_tokens=False)
                    assert ids==pair.bt.encode(w,add_special_tokens=False)
                    p=pair.prefix(k,r['user'],wrong.get(q,''))
                    seed=seed_for('p01d-paired',ds,q,c,'W150')
                    sc=statistics(p,ids,seed)
                    if k=='P1a' and c in ('OFF','ON100') and q in asym_ids:
                        sc['asym']=statistics(p,ids,seed,True)
                    chunk.append(dict(qid=q,condition=c,domain=r['domain'],**sc))
                save(path,''.join(json.dumps(x,allow_nan=False)+'\n' for x in chunk))
                if i==0:profile(f'{scope} {ds} {f} {k}',len(chunk),time.monotonic()-start,sum(torch.cuda.max_memory_allocated(j) for j in range(torch.cuda.device_count()))//2**20,len(source))
            expected={(c,r['qid']) for c,r,text in source if window(text,150) is not None}
            rows=[r for path in sorted(dest.glob('*.jsonl')) for r in read(path)]
            keys={(r['condition'],r['qid']) for r in rows}
            if len(rows)!=len(expected) or keys!=expected:
                raise ValueError(f'Incomplete scores: {ds}/{f}/{scope}/{k}')
    save(RUN/f'completed/{scope}_{f}', 'validated\n')
if __name__=='__main__':
    try:
        if sys.argv[1]=='audit':audit_templates()
        else:
            family,scope=sys.argv[1:]
            run_once(RUN/f'completed/{scope}_{family}',run,family,scope)
    except Exception:
        failed('M2/M3b '+str(sys.argv[1:]),'scores 按批次落盘');raise
