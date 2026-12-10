import sys
import difflib
import time
import torch
from transformers import AutoTokenizer
import generate
from generate import Engine,decode,unpack
from text_ops import seed_for
from common import *
SYSTEM="You are a helpful assistant."
def template(tok):
    src=tok.chat_template
    assert src.count('strftime_now("%d %B %Y")')==1
    return src.replace('strftime_now("%d %B %Y")','"10 December 2026"')
def prefix(tok,user,thinking):
    return tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=user)],chat_template=template(tok),tokenize=True,add_generation_prompt=True,enable_thinking=thinking)
def run():
    generate.MODEL=MODELS/'SmolLM3-3B'
    tok=AutoTokenizer.from_pretrained(generate.MODEL)
    src=(generate.MODEL/'chat_template.jinja')
    diff=''.join(difflib.unified_diff(src.read_text().splitlines(True),template(tok).splitlines(True)))
    audit=src.read_text()+'\nSHA-256 '+sha(src)+'\n'+diff
    for c in (False,True):
        p=prefix(tok,"Write a helpful response.",c)
        audit+='\n'+decode(tok,p)+'\n'+json.dumps(dict(ids=p,prefix_length=len(p)))
    save(REPORT/'m3_smollm3_audit.md',audit)
    eos=json.loads((generate.MODEL/'generation_config.json').read_text())['eos_token_id']
    if isinstance(eos,int):eos=[eos]
    engine=Engine('transformers',12288,eos)
    if engine.model.generation_config.pad_token_id is None:engine.model.generation_config.pad_token_id=eos[0]
    for phase in ('warm','test'):
        group=[]
        for ds in ('RAID','HC3'):
            formal=read(RUN/f'splits/{ds}-S60.jsonl')
            warm=read(OLD/f'splits/{ds}-warm.jsonl')[:6]
            assert not {r['qid'] for r in warm}&{r['qid'] for r in formal}
            group.extend(warm if phase=='warm' else formal)
        summary=[]
        for c in ('OFF','ON100'):
            started=time.monotonic();result=[]
            for i in range(0,len(group),4):
                batch=group[i:i+4]
                paths=[RUN/f"generations/{phase}/{c}/{r['qid']}.json" for r in batch]
                if not all(p.exists() for p in paths):
                    ps=[prefix(tok,r['user'],c!='OFF') for r in batch]
                    seeds=[seed_for('p01d-smol',r['qid'],c) for r in batch]
                    answers=engine.batch(ps,seeds,8192 if c=='ON100' else 1024)
                    for r,p,seed,ids,path in zip(batch,ps,seeds,answers,paths):
                        x=unpack(tok,r,c,(p,p,[]),None,*ids,eos)
                        x.update(seed=seed,template_hash=hashlib.sha256(template(tok).encode()).hexdigest())
                        save(path,json.dumps(x))
                result.extend(json.loads(p.read_text()) for p in paths)
            if phase=='warm':
                valid=sum(r['natural'] for r in result)
                thoughts=sum(bool(r['think_ids']) for r in result)
                leaks=sum(any(s in r['answer'] for s in ('<think>','</think>')) for r in result)
                profile('SmolLM3 '+c,len(result),time.monotonic()-started,round(torch.cuda.max_memory_allocated()/2**20),120)
                audit+=f'\n{c} natural={valid}/12 nonempty={thoughts}/12 leak={leaks}/12\n'+json.dumps([(r['qid'],r['think_tokens'],len(r['answer'].split())) for r in result])
                save(REPORT/'m3_smollm3_audit.md',audit)
                summary.append(valid>=11 and (thoughts>=11 if c=='ON100' else leaks==0))
        if phase=='warm':assert all(summary),'SmolLM3 warm gate failed'
def audit_outputs():
    from text_ops import clean,window
    folder=MODELS/'SmolLM3-3B'
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    eos=json.loads((folder/'generation_config.json').read_text())['eos_token_id']
    stops={eos} if isinstance(eos,int) else set(eos)
    template_hash=hashlib.sha256(template(tok).encode()).hexdigest()
    records=['|阶段|库|模式|篇数|自然结束|非空思考|W150 合格|','|---|---|---|---:|---:|---:|---:|']
    for phase in ('warm','test'):
        for ds in ('RAID','HC3'):
            source=read(RUN/f'splits/{ds}-S60.jsonl') if phase=='test' else read(OLD/f'splits/{ds}-warm.jsonl')[:6]
            for mode in ('OFF','ON100'):
                natural=thought=valid=0
                for r in source:
                    x=json.loads((RUN/f"generations/{phase}/{mode}/{r['qid']}.json").read_text())
                    assert (x['qid'],x['dataset'],x['condition'],x['template_hash'])==(r['qid'],ds,mode,template_hash)
                    chat=prefix(tok,r['user'],mode=='ON100')
                    assert x['chat_ids']==chat and x['answer']==decode(tok,x['answer_ids'])
                    ids=x['generated_ids']
                    body=ids[:-1] if ids and ids[-1] in stops else ids
                    assert x['answer_context_ids']+x['answer_ids']==chat+body
                    natural+=int(x['natural']);thought+=int(bool(x['think_ids']))
                    valid+=int(x['natural'] and window(clean(x['answer'])[0],150) is not None)
                records.append(f'|{phase}|{ds}|{mode}|{len(source)}|{natural}|{thought}|{valid}|')
    marker='## 生成落盘复核'
    report=REPORT/'m3_smollm3_audit.md'
    save(report,report.read_text().partition(marker)[0].rstrip()+'\n\n'+marker+'\n\n'+'\n'.join(records)+'\n')

if __name__=='__main__':
    try:
        if sys.argv[1:]==['audit']:
            audit_outputs()
            sys.exit(0)
        import fcntl
        with (RUN/'locks/smollm3_generation').open('a') as claim:
            try:
                fcntl.flock(claim,fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(0)
            marker=RUN/'completed/smollm3_generation'
            if not marker.exists():
                run()
                for mode in ('OFF','ON100'):
                    assert len(list((RUN/f'generations/test/{mode}').glob('*.json')))==120
                save(marker,'240 formal outputs\n')
    except Exception:
        failed('M3a','原子文件按 qid 保存');raise
