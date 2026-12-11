"""Copy only verified results to a compact return directory. Stage failures stay visible."""
import argparse, csv, hashlib, json, os, shutil
from pathlib import Path
STAGES=('check','tables','a1','smol','old-m4','s2','s1','smol-warm','m4-warm','m4-generate','m4-score','m4-summary')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def collect(root,mode):
    report=root/'report'
    status=root/'state'
    src=report/'provenance.json'
    if not src.is_file() or src.is_symlink():
        raise ValueError('Missing provenance')
    doc=json.loads(src.read_text())
    # No token arrays, examples, inference traces, logs, or local paths from private/ are copied.
    payload={'provenance.json':src}
    records={}
    for stage in STAGES:
        stamp=status/(stage+'.status')
        check=status/(stage+'.sha256')
        record=stamp.read_text().strip() if stamp.exists() else 'NOT_RUN'
        records[stage]=record
        if stage=='m4-warm' and record.startswith('FAILED-'):
            gate=report/stage/'m4_warm.json'
            if gate.is_file() and gate.resolve()==gate and json.loads(gate.read_text()).get('pass_numeric') is False:
                payload['m4-warm/m4_warm.json']=gate
        if not record.startswith('OK '):
            continue
        files=check.read_text().splitlines()
        if not files:
            raise ValueError('No manifest '+stage)
        for line in files:
            expected,name=line.split(None,1)
            f=report/name
            if (f.parent!=report/stage or f.resolve()!=f or f.suffix not in ('.csv','.json','.txt')
                or not f.is_file() or f.stat().st_size>8*1024**2 or sha(f)!=expected):
                raise ValueError('Invalid or changed result '+name)
            payload[name]=f
    stages=STAGES[:7] if mode=='cpu' else STAGES
    passed=all(records[k].startswith('OK ') for k in stages)
    state=dict(scope=mode,all_requested_stages_ok=passed,stages=records,
               missing_frozen=[k for k,v in doc['frozen_inputs'].items() if v=='missing'],
               note='Execution status only. Does not assign scientific support.')
    # Content address allows packaging a partial run and later the completed run.
    signature=hashlib.sha256((json.dumps(state,sort_keys=True)+''.join(sha(p) for p in payload.values())).encode()).hexdigest()[:16]
    final=root/('export_'+mode+'_'+signature)
    if not final.exists():
        tmp=root/('export_tmp_'+str(os.getpid()))
        tmp.mkdir()
        for name,f in payload.items():
            (tmp/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,tmp/name)
        (tmp/'stage_status.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf8')
        sums=''.join(sha(f)+'  '+str(f.relative_to(tmp))+'\n' for f in sorted(tmp.rglob('*')) if f.is_file())
        (tmp/'SHA256SUMS').write_text(sums,encoding='utf8')
        tmp.rename(final)
    for name,p in payload.items():
        if sha(final/name)!=sha(p):
            raise ValueError('Export drift: '+name)
    print(str(final))
    print('complete' if passed else 'partial; inspect stage_status.json')
    return passed
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--scope',choices=['cpu','full'],required=True)
    a=p.parse_args()
    if a.run.resolve().parent!=Path('/data/zhongxu/thinking-detection-paper/runs/P01e_A_v2'):
        raise SystemExit('unexpected output path')
    raise SystemExit(0 if collect(a.run.resolve(),a.scope) else 5)
