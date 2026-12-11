"""No model loading. Freeze historical dependencies and the P01e implementation."""
from pathlib import Path
import argparse, hashlib, json, sys, os, platform
from importlib.metadata import version,PackageNotFoundError

HERE=Path(__file__).resolve().parent
REF='aeee85fe7fcdff9b033bb42a81ecd97fa579e2bb'
SPLITS={
'RAID-S60.jsonl':'db83b253e74b2cc8cc6e72345047aa17dee04413d3c153b923e29fa9b5118792',
'RAID-S30.jsonl':'313f5be3904e63e59726d3ed91d8fd34993ee0c6b3e513faa01ba170980e702f',
'HC3-S60.jsonl':'73c438aa945e501410ba4efca325ab008453222c1ce82a5cecc21b70ab5caa8c',
'HC3-S30.jsonl':'c9278ed2a0b43f540c20fe5d0bd4f969d4c20b3aef51a24a6d31d03c8599ef48'}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def original(repo):
    checks={}
    for s in (HERE/'source_blobs.txt').read_text().splitlines():
        expected,f=s.split()
        v=(repo/f).read_bytes()
        blob=hashlib.sha1(b'blob '+str(len(v)).encode()+b'\0'+v).hexdigest()
        if blob!=expected:
            raise ValueError('Historical dependency has changed. Inspect instead of overwriting: '+f)
        checks[f]=blob
    return checks
def packages():
    result={}
    for key in ['numpy','scipy','pandas','scikit-learn','torch','transformers']:
        try:
            result[key]=version(key)
        except PackageNotFoundError:
            result[key]=None
    return result
def school(base,run,info):
    if base.resolve()!=Path('/data/zhongxu/thinking-detection-paper') or run.resolve().parent!=base/'runs/P01e_A_v2':
        raise ValueError('Use the school data root and a fresh P01e_A_v2 run id')
    if sys.version_info < (3,10) or not __debug__:
        raise ValueError('Need Python >=3.10, assertions enabled')
    d=base/'runs/P01d'
    paths={k:d/'splits'/k for k in SPLITS}
    paths['metrics.json']=base/'runs/P01/report/metrics.json'
    expected=dict(SPLITS,**{'metrics.json':'45bc767bd9bf47c0d05bea00157ea42ab430af67efc179559d954f880dc37e01'})
    info['frozen_inputs']={name:sha(f) if f.is_file() else 'missing' for name,f in paths.items()}
    if any(x!='missing' and expected[k]!=x for k,x in info['frozen_inputs'].items()):
        raise ValueError('Unexpected S30/S60 or P01 input hashes. Inspect before running.')
    # Missing input is stage-local. Never silently substitute a different split.
    for name in ('primary_algorithm.json','m3_valid.csv','m3_cross_matrix.csv','m2_template_decomp.csv',
                 'm4_question_level.csv','m1_s2_raid_3protocols.csv','SHA256SUMS'):
        path=d/'report'/name
        info['frozen_inputs'][name]=sha(path) if path.exists() else 'missing'
    for key in ('TMPDIR','HF_HOME','PIP_CACHE_DIR','MODELSCOPE_CACHE','XDG_CACHE_HOME',
                'TORCH_HOME','CUDA_CACHE_PATH','TRITON_CACHE_DIR','HF_DATASETS_CACHE','HF_HUB_CACHE'):
        if not os.environ.get(key) or base not in Path(os.environ[key]).resolve().parents:
            raise ValueError('Cache outside data root or unset: '+key)
    info['python']=platform.python_version()
    info['packages']=packages()
    local={f.name:sha(f) for f in sorted(HERE.iterdir()) if f.is_file() and f.suffix in ('.py','.sh','.txt')}
    info['code_sha256']=local
    target=run/'report/provenance.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if json.loads(target.read_text(encoding='utf8'))!=info:
            raise ValueError('Code, inputs or environment changed. Choose a different run id.')
    else:
        tmp=target.with_suffix('.tmp')
        tmp.write_text(json.dumps(info,indent=2,sort_keys=True),encoding='utf8')
        tmp.replace(target)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=HERE.parents[1])
    p.add_argument('--base',type=Path)
    p.add_argument('--run',type=Path)
    a=p.parse_args()
    info=dict(commit_reference=REF,source_blobs=original(a.repo))
    if a.base or a.run:
        if not a.base or not a.run:
            p.error('Supply both --base and --run')
        school(a.base,a.run,info)
    print('Historical dependencies OK:',len(info['source_blobs']))
