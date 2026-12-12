"""P01f school runner. State records execution only, never scientific acceptance."""
import argparse,csv,fcntl,os,re,shutil,subprocess,sys,tempfile,time,traceback
from pathlib import Path
from contextlib import ExitStack,contextmanager
from datetime import datetime,timezone
import guard as g

ROOT=g.BASE/'runs/P01f_A_v1'
VISIBLE=('q','l','s2')
GPU=('mechanism',*VISIBLE,'news')
STAGES=('check','joint','m4check','mechanism',*VISIBLE,'summary','news','news-summary')
EXPORTS={
    'check':['tests.json'],'joint':['joint_cells.csv','joint_contrasts.csv','joint_margins.csv','joint_curve.csv','joint_parity.csv','joint_run.json'],
    'm4check':['m4_cache.json'],'mechanism':['f8_decomposition.csv','f10_prefix.csv','f12_association.csv','mechanism_checks.json']}
for t in (*VISIBLE,'news'):
    EXPORTS[t]=['visible_run.json']
for t in ('summary','news-summary'):
    EXPORTS[t]=['visible_coverage.csv','visible_f9.csv','visible_f11.csv']

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def record(run,stage):
    p=run/'state'/(stage+'.json')
    return g.read(p) if p.is_file() else {'status':'NOT_RUN'}

def passed(run,stage):
    return record(run,stage)['status']=='OK'

def members(run):
    return [s for s in VISIBLE if passed(run,s)]

def check_file(path):
    g.need(path.resolve()==path and path.is_file() and 0<path.stat().st_size<=16*1024**2,'bad artifact '+path.name)
    if path.suffix=='.csv':
        with path.open(newline='',encoding='utf8') as stream:
            reader=csv.reader(stream)
            header=next(reader)
            g.need(header and not set(header)&{'qid','title','body','text','raw','answer','prompt','user','think_ids','input_ids'},'non-aggregate columns')
            g.need(next(reader,None) is not None,'Empty CSV '+path.name)
    return g.sha(path)

def files(run,stage):
    return {name:check_file(run/'report'/stage/name) for name in EXPORTS[stage]}

def verified(run,stage):
    stamp=record(run,stage)
    g.need(stamp['status']=='OK' and stamp['files']==files(run,stage),'missing or changed '+stage)

def export(run,scope):
    stages=STAGES[:3] if scope=='cpu' else STAGES[:8]
    records={s:record(run,s) for s in STAGES}
    if passed(run,'summary') and records['summary'].get('included')!=members(run):
        records['summary']={'status':'STALE_RUN_SUMMARY_AGAIN'}
    info={'rid':run.name,'scope':scope,'stages':records,
          'all_requested_stages_ok':all(records[t]['status']=='OK' for t in stages),
          'interpretation':'Operational status only. Exploratory analyses. Inspect coverage and missing rows.'}
    prov=run/'report/provenance.json'
    payload={'provenance.json':prov}
    for stage in (STAGES[:3] if scope=='cpu' else STAGES):
        if records[stage]['status']!='OK': continue
        verified(run,stage)
        for name in EXPORTS[stage]:
            payload[stage+'/'+name]=run/'report'/stage/name
    hashes={k:check_file(p) for k,p in payload.items()}
    target=run/('export_'+scope+'_'+g.digest([hashes,info])[:16])
    g.need(target.resolve()==target,'linked export')
    if not target.exists():
        d=Path(tempfile.mkdtemp(prefix='export_tmp_',dir=run))
        for k,p in payload.items():
            (d/k).parent.mkdir(exist_ok=True)
            shutil.copyfile(p,d/k)
        g.write(d/'stage_status.json',info)
        names=sorted([*payload,'stage_status.json'])
        (d/'SHA256SUMS').write_text(''.join(g.sha(d/k)+'  '+k+'\n' for k in names))
        d.rename(target)
    g.need(g.read(target/'stage_status.json')==info,'export state drift')
    for k,h in hashes.items():
        g.need(check_file(target/k)==h,'export drift: '+k)
    names=sorted([*payload,'stage_status.json'])
    g.need((target/'SHA256SUMS').read_text()==''.join(g.sha(target/k)+'  '+k+'\n' for k in names),'export integrity')
    g.need({str(p.relative_to(target)) for p in target.rglob('*') if p.is_file()}==set(names)|{'SHA256SUMS'}
           and not any(p.is_symlink() for p in target.rglob('*')),'extra or linked export')
    print(target,flush=True)
    return 0 if info['all_requested_stages_ok'] else 5

@contextmanager
def lock(path):
    with path.open('a') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise Busy('busy '+path.name)
        yield

class Busy(RuntimeError): pass

def gpu(stack,slots):
    for x in slots.split(','):
        stack.enter_context(lock(ROOT/f'gpu{x}.lock'))
        procs=subprocess.check_output(['nvidia-smi','-i',x,'--query-compute-apps=pid','--format=csv,noheader'],text=True)
        if procs.strip(): raise Busy('busy GPU '+x)
    from gpu_wait import other_processes
    if other_processes(set(slots.split(','))): raise Busy('GPU in use')

def invoke(args,stream,slots=''):
    print('running',args[0],now(),file=stream,flush=True)
    subprocess.run([sys.executable,'-B',*args],cwd=g.HERE,env=dict(os.environ,CUDA_VISIBLE_DEVICES=slots),
                   stdout=stream,stderr=subprocess.STDOUT,check=True)

def execute(run,t,slots,log,meta):
    out=run/'report'/t
    out.mkdir(exist_ok=True)
    if t=='check':
        invoke(['-m','unittest','discover','-s','.','-p','test_*.py','-v'],log)
        g.write(out/'tests.json',{'status':'passed','suite':'p01f'})
        return
    news=t.startswith('news')
    stage='s2' if t=='news' else 'summary' if news else t
    if t!='joint' and not news:
        if t!='m4check': verified(run,'m4check')
        g.inputs(g.BASE,'m4check')
        z=g.validate_m4(g.BASE)
        if t=='m4check':
            g.write(out/'m4_cache.json',z)
            return
        g.need(g.read(run/'report/m4check/m4_cache.json')==z,'M4 drift')
    g.inputs(g.BASE,t)
    work=run/'private'/('news' if news else stage if stage in ('joint','mechanism') else 'visible')
    work.mkdir(exist_ok=True,parents=True)
    common=['--base',str(g.BASE),'--out',str(out),'--work',str(work),'--reps','5000','--seed','20261212']
    if t=='joint':
        invoke(['joint.py',*common],log)
        return
    with ExitStack() as stack:
        if stage in (*VISIBLE,'mechanism'):
            meta['model_fingerprint']=g.model_check(g.BASE,'q' if t=='mechanism' else stage,run)
            gpu(stack,slots)
        if t=='mechanism':
            invoke(['mechanism.py',*common],log,slots)
            return
        include=[]
        add=[]
        if stage=='summary':
            include=['s2'] if news else members(run)
            g.need(include,'No successful visible scores')
            for s in include: verified(run,'news' if news else s)
            add=['--include',','.join(include)]
            meta['included']=include
        if news: add+=['--news-only']
        meta['historical_inputs']=g.visible_inputs(g.BASE,stage,include,news)
        if stage=='summary':
            for k in include:
                prev=record(run,'news' if news else k)['historical_inputs']
                g.need(all(meta['historical_inputs'][i]==v for i,v in prev.items()),'Input changed since scoring')
        invoke(['visible.py',*common,'--stage',stage,*add],log,slots)

def run_one(run,t,slots):
    if t!='check': verified(run,'check')
    if passed(run,t):
        verified(run,t)
        if t!='summary' or record(run,t)['included']==members(run):
            print(t,'verified. Skipping.')
            return 0
    meta=dict(status='RUNNING',utc_start=now(),pid=os.getpid(),gpu=slots or None)
    state=run/'state'/(t+'.json')
    g.write(state,meta)
    started=time.monotonic()
    with (run/'logs'/(t+'.log')).open('a',encoding='utf8') as log:
        try:
            execute(run,t,slots,log,meta)
            meta.update(files=files(run,t),status='OK')
            rc=0
        except BaseException as e:
            traceback.print_exc(file=log)
            rc=75 if isinstance(e,Busy) else 1
            meta.update(status='BUSY' if rc==75 else 'FAILED',exception=type(e).__name__)
        meta.update(elapsed_seconds=round(time.monotonic()-started,3),utc_end=now())
        g.write(state,meta)
        print(t,meta['status'],meta['elapsed_seconds'],'sec',flush=True)
        return rc

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('rid')
    ap.add_argument('stage',choices=(*STAGES,'cpu','status','export-cpu','export-full'))
    ap.add_argument('slots',nargs='?',default='')
    a=ap.parse_args()
    t=a.stage
    g.need(re.fullmatch('F_[A-Za-z0-9_-]{1,56}',a.rid),'Bad RID')
    g.need(a.slots in (('0,1',) if t in ('q','l','mechanism') else ('0','1') if t in ('news','s2') else ('',)),'Invalid physical GPU slots')
    g.need(os.environ.get('BASE_DIR')==str(g.BASE) and sys.version_info>=(3,10) and __debug__,'Use run_school.sh with Python >=3.10')
    run=ROOT/a.rid
    if t=='status':
        g.need(run.is_dir(),'Unknown RID')
        for s in STAGES: print(s,record(run,s)['status'])
        if passed(run,'summary') and record(run,'summary')['included']!=members(run):
            print('Re-run summary for additional stages')
        return 0
    if t not in ('cpu','check'): g.need((run/'report/provenance.json').is_file(),'Run check or cpu first')
    for d in (run,run/'private',run/'report',run/'logs',run/'state'):
        g.need(d.resolve()==d,'Linked output path')
        d.mkdir(parents=True,exist_ok=True)
    with lock(run/'state/run.lock'):
        g.need(not any(p.is_symlink() for p in run.rglob('*')),'Unexpected links in run')
        g.freeze(run/'report/provenance.json',g.provenance(g.HERE.parents[1]))
        if t.startswith('export-'): return export(run,t.split('-')[1])
        if t=='cpu':
            if run_one(run,'check',''): return 1
            status=[run_one(run,s,'') for s in ('m4check','joint')]
            return int(any(status))
        return run_one(run,t,a.slots)
if __name__=='__main__':
    os.umask(0o077)
    try: sys.exit(main())
    except Busy as exc: print(exc,file=sys.stderr); sys.exit(75)
