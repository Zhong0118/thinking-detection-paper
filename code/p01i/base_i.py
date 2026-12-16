"""All P01i writes are below OUT. H is the unchanged H0/H1 input root."""
import csv, hashlib, json, os, time
from pathlib import Path
import numpy as np
from common import table, save

B=Path(os.environ['BASE_DIR'])
H=Path(os.environ['H'])
H1=H/'H1'
OUT=Path(os.environ['OUT'])
assert OUT.parent==B/'runs/P01i_decision_v1' and H==B/'runs/P01h_A2'
P=OUT/'private'
R=OUT/'report'
RUNS=[f'{g}-{r}' for g in 'QS' for r in ('natural-1','natural-2','bridge-1')]
MODES=['OFF','ON100']
OLD=[f'{a}_{f}' for f in 'QLS' for a in ('lapd','fast')]
NINE=OLD+['A_'+f for f in 'QLS']
EXTRA=['S1','S2','D3']
ALPHA=[.005,.01,.02,.05]
VIEWS=['legacy_h1','flat_h1','source_raw','source_clean']
def dump(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def put(p,x):
    save(p,dump(x)+'\n')
def get(p):
    return json.loads(p.read_text())
def csvs(p):
    with p.open() as f:return list(csv.DictReader(f))
def lines(p):
    with p.open() as f:
        for line in f: yield json.loads(line)
def records(p,rows):
    save(p,''.join(dump(r)+'\n' for r in rows))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''): h.update(chunk)
    return h.hexdigest()
def digest(x):
    return hashlib.sha256((x if isinstance(x,str) else dump(x)).encode()).hexdigest()
def log(name,**data):
    with (P/'events.jsonl').open('a') as f:
        f.write(dump(dict(time=time.time(),event=name,**data))+'\n')
def score_values(r,f):
    z={a+'_'+f:r[a] for a in ('fast','lapd')}
    z.update({a+'_'+f:r['moments'][k]['z'] for a,k in zip('FAWL',['fast','align','weighted','lapd'])})
    assert np.isfinite(list(z.values())).all()
    return z
def iid(run,q,mode):return run+'|'+q+'|'+mode
def summary(a):
    lo,hi=np.quantile(a[1:],[.025,.975])
    return dict(point=a[0],lo=lo,hi=hi)
