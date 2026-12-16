"""Non-preemptive, physical GPU locks. No generation or legacy dispatch."""
import fcntl,subprocess,sys
from base_i import *

def available():
    def smi(fields):
        return [s.split(', ') for s in subprocess.check_output(['nvidia-smi',fields,'--format=csv,noheader,nounits'],text=True).splitlines()]
    used={a for a,pid in smi('--query-compute-apps=gpu_uuid,pid')}
    return {uuid:int(i) for i,uuid,mb in smi('--query-gpu=index,uuid,memory.used') if uuid not in used and int(mb)<600}

def lock(path):
    fp=path.open('a')
    try:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        fp.close();return None
    return fp

def main():
    handle=lock(P/'queue.lock')
    assert handle
    plan=get(R/'plans.json')
    assert get(R/'choice_pool_audit.json')['bootstrap']==5000
    assert get(P/'checks.json')['ok']
    code={k:sha(Path(k)) for k in ('score.py','base_i.py','gpu_queue.py','run.sh','plan_scores.py')}
    spec=dict(analysis='post-hoc only',generation_count=0,head=get(R/'inputs.json')['mac']['head'],
        runs=RUNS,primary_source='SE',windows='W150 only, arXiv and W100 historical only',modes=MODES,
        alpha=ALPHA,main=.01,threshold='calibration linear p99, strict >, shared across runs',
        pools=[OLD,NINE,NINE+[k for k in EXTRA if k in plan]],refit=5000,bootstrap_chunk=64,
        seeds=dict(fold='20261214 gi 99',calibration=[20261214,0],held=[20261215,201],prompt='20261215 gi 301'),
        rules=['fixed_OFF','fixed_ON','natural1_OFF','natural1_ON'],evaluation='other fold natural2, uniform exact ties',
        views=VIEWS,raw='HTMLParser visible text, headings, bold/italic, numbered and unordered lists, paragraphs. No added link content. Full-clean offset W150, extend to end of last raw word.',
        matrix='source pair QL for Q, SL for S, natural1+bridge; flat QLS and available S1 S2 D3 for all six',
        numerical='Q/L/S anchor and S1/S2 parity 1e-3; D3 negative continuous score, sequential BF16 official logits and metrics',
        code=code,files={f:sha(R/f) for f in ('inputs.json','plans.json','samples.json','choice_pool_audit.json')})
    path=R/'protocol.json'
    if path.exists():assert spec==get(path)
    else:put(path,spec)
    todo=[f for f in ('L','Q','S','D3','S2','S1') if f in plan]
    for f in todo.copy():
        p=R/f'progress_{f}.json'
        if p.exists() and get(p)['complete']:todo.remove(f)
    live={};failed=[]
    log('queue_start',todo=todo)
    while todo or live:
        for u,(f,pr,fp,t) in list(live.items()):
            ret=pr.poll()
            if ret is not None:
                log('gpu_exit',family=f,uuid=u,code=ret,wall=time.time()-t)
                if ret:failed.append(f)
                fp.close()
                del live[u]
        for u,i in available().items():
            if not todo or u in live:continue
            fp=lock(B/'runs/P01i_decision_v1'/f'{u}.lock')
            if not fp:continue
            if u not in available():
                fp.close()
                continue
            f=todo.pop(0)
            log('gpu_start',family=f,uuid=u,card=i)
            with (P/'logs'/f'{f}.log').open('a') as stream:
                proc=subprocess.Popen(['bash','run.sh',OUT.name,'score',f,u],stdout=stream,
                         stderr=subprocess.STDOUT,pass_fds=(fp.fileno(),))
            live[u]=(f,proc,fp,time.time())
        put(P/'queue.json',dict(updated=time.time(),todo=todo,running={u:a[0] for u,a in live.items()},
                               failures=failed,finished=not todo and not live))
        if live or todo:time.sleep(30)
    log('queue_done',failures=failed)
if __name__=='__main__':main()
