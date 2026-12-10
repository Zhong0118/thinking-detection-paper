import importlib.util
import random
import re
import sys
import time
from collections import Counter
import numpy as np
import torch
import transformers
from common import *
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'p02'))
from eval_b import evaluate
from scipy.stats import binomtest
from text_ops import seed_for

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def documents():
    splits=ROOT/'runs/P02/report/splits'
    cal=(splits/'LLMTrace_train_en_human.txt').read_text().splitlines()
    dev=(splits/'LLMTrace_dev_en.txt').read_text().splitlines()
    assert len(cal)==10258 and len(dev)==5534
    cal=random.Random(seed_for('p01d-M5')).sample(cal,3000)
    out={}
    for split,ids in [('train',set(cal)),('valid',set(dev))]:
        path=next((ROOT/'b_data/LLMTrace').glob(f'*/{split}.jsonl'))
        for i,line in enumerate(path.open(),1):
            key=f'LLMTrace/{split}/{i}'
            if key in ids:
                d=json.loads(line)
                out[key]=dict(doc_id=key,text=d['text'],label=d['label'],generator=d['model'],ai_char_intervals=d['ai_char_intervals'],topic=d['topic_id'])
    assert not {out[k]['topic'] for k in cal}&{out[k]['topic'] for k in dev}
    assert Counter(out[k]['label'] for k in dev)==dict(human=2056,ai=1352,mixed=2126)
    return [out[k] for k in cal+dev]
def sentences(text):
    edges=[(m.start(),m.end()) for m in re.finditer(r"""(?<=[.!?])\s+|(?<=[.!?]["'”’])\s+|[\r\n]+""",text)]
    start=0;out=[]
    for end,nxt in edges+[(len(text),len(text))]:
        part=text[start:end]
        if part.strip():out.append((start+len(part)-len(part.lstrip()),start+len(part.rstrip())))
        start=nxt
    return out
def adaloc(batch):
    original=Path.home()/'projects/coauthor-location-pilot-20261201'
    ada=module('run_existing',Path.home()/'projects/sparse-confirm-20261202/run_existing.py')
    offsets=[sentences(x['text']) for x in batch]
    docs=[(x['doc_id'],[x['text'][a:b] for a,b in ranges]) for x,ranges in zip(batch,offsets)]
    seeds=[ada.ada_scores(docs,original/'weights/roberta-large-openai-detector',p) for p in (original/'adaloc-output/adaloc_full.safetensors',ROOT.parent/'sparse-authorship-paper/checkpoints/adaloc_seed2/adaloc_full.safetensors')]
    for x,ranges,s,t in zip(batch,offsets,*seeds):
        v=np.zeros(len(x['text']))
        for (a,b),z in zip(ranges,(np.asarray(s)+t)/2,strict=True):v[a:b]=z
        yield v
@torch.inference_mode()
def score(name,docs):
    disk=ROOT.parent/'sparse-authorship-paper/known_location'
    sys.path.append(str(disk/'pylib'))
    os.environ['NLTK_DATA']=str(disk/'nltk_data')
    os.environ['TRANSFORMERS_OFFLINE']='1'
    model=None
    if name!='AdaLoc':
        old=module('score_old',Path.home()/'projects/sparse-authorship-paper/known_location/score.py')
        model=(old.Giga if name=='GigaCheck' else old.Damasha)('cuda:0')
    start=time.monotonic()
    for a in [0,*range(50,len(docs),256)]:
        group=docs[a:a+(50 if a==0 else 256)]
        path=RUN/f'dir_b/{name}/{a}.npz';path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            from gpu_wait import other_processes
            if other_processes(set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))):
                raise RuntimeError("GPU occupied during M5; release and resume at saved chunk")
            values=adaloc(group) if model is None else (model.score(x['text'])[0][0] for x in group)
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as dst:np.savez_compressed(dst,**{x['doc_id']:v for x,v in zip(group,values,strict=True)})
            tmp.replace(path)
            if a==0:profile('M5 '+name,50,time.monotonic()-start,round(torch.cuda.max_memory_allocated()/2**20),len(docs))
        with np.load(path) as f:
            for x in group:x['scores']=f[x['doc_id']]
def metrics(name,docs):
    cal,dev=docs[:3000],docs[3000:]
    result=[]
    groups={}
    for label in ('human','ai','mixed'):
        z=[x for x in dev if x['label']==label]
        groups[label,'all']=z
        if label=='human':groups[label,'first500']=z[:500]
        else:
            for gen in set(x['generator'] for x in z):groups[label,'generator/'+gen]=[x for x in z if x['generator']==gen]
            if label=='mixed':groups[label,'non-gemini-2.5-flash']=[x for x in z if x['generator']!='gemini-2.5-flash']
    for (label,key),z in groups.items():
        for a,v in evaluate(cal,z,.5,protocol='llmtrace').items():
            cc=v['characters_end_to_end'];fp=v['fp_all_characters'];den=sum(fp[k] for k in ('edge','inside','isolated_span'))
            ci=binomtest(sum(v['alarm_counts'].values()),len(z)).proportion_ci()
            result.append(dict(baseline=name,label=label,group=key,alpha=a,threshold=v['threshold'],n=len(z),alert=sum(v['alarm_counts'].values())/len(z),alert_lo=ci.low,alert_hi=ci.high,char_precision=cc['precision'],char_recall=cc['recall'],char_f1=cc['f1'],span_f1=v['spans'].get('f1'),**{k:(fp[j]/den if den else None) for k,j in [('edge','edge'),('inside','inside'),('whole','isolated_span')]}))
    for label in ('mixed','ai'):
        for a in (.01,.05):
            group=[r for r in result if r['label']==label and r['alpha']==a and r['group'].startswith('generator/')]
            result.append(dict(baseline=name,label=label,group='generator_macro',alpha=a,n=sum(r['n'] for r in group),**{k:np.mean([r[k] for r in group if r[k] is not None]) if any(r[k] is not None for r in group) else None for k in ('alert','char_precision','char_recall','char_f1','span_f1','edge','inside','whole')}))
    return result
if __name__=='__main__':
    name=sys.argv[1];torch.set_num_threads(3)
    try:
        docs=documents();score(name,docs);table(RUN/f'dir_b/{name}.csv',metrics(name,docs))
        save(RUN/f'dir_b/{name}.env',f'{sys.executable} torch={torch.__version__} transformers={transformers.__version__}\n')
    except Exception:
        failed('M5 '+name,'分块位于 dir_b/'+name);raise
