"""Single-GPU staging, published LAPD/Fast plus the full analytic ablation on W150."""
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from common import save,sha
from h1 import H,WORK,REPORT,VERSION,RUNS,paths,file_rows,lock
from m2_templates import Pair,logits,fast_stat
from moments import moments
from text_ops import window,seed_for


def documents(run):
    if run=='human':
        for info in file_rows('external_manifest.csv'):
            filename = info['file']
            role = filename.split('-')[-1].split('.')[0]
            if role=='prompt':
                continue
            path = H/'private'/filename
            assert sha(path)==info['sha256']
            with path.open() as stream:
                for r in map(json.loads,stream):
                    yield dict(qid=r['qid'],domain=r['domain'],source=filename.split('-')[0],
                               mode=role),window(r['human'],150)
    else:
        if run=='warm':
            batches = [json.loads((WORK/f'warm_{f}.json').read_text()) for f in 'QS']
        else:
            assert run in RUNS and json.loads((REPORT/f'{run}_progress.json').read_text())['complete']
            batches = (json.loads(p.read_text())['outputs'] for p in sorted((WORK/run).glob('*.json')))
        for batch in batches:
            for r in batch:
                if not (r['valid'] and r['w150']):
                    continue
                qid = r['run']+'/'+r['qid'] if run=='warm' else r['qid']
                yield dict(qid=qid,domain=r['domain'],source=r['source'],mode=r['mode']),window(r['text'],150)


class Scorer:
    def __init__(self,family):
        self.family = family
        folders = paths(family)
        self.bt,self.tok = [AutoTokenizer.from_pretrained(p,local_files_only=True) for p in folders]
        self.base,self.inst = [AutoModelForCausalLM.from_pretrained(p,dtype=torch.bfloat16,
                               local_files_only=True).eval() for p in folders]
        self.stat = fast_stat()

    def encode(self,text):
        ids = self.tok.encode(text,add_special_tokens=False)
        assert len(ids)>1 and ids==self.bt.encode(text,add_special_tokens=False)
        return ids

    @torch.inference_mode()
    def score(self,run,part):
        self.base.cuda()
        refs = [logits(self.base,[],ids).cpu() for r,ids in part]
        self.base.cpu()
        self.inst.cuda()
        output = []
        for (r,ids),ref in zip(part,refs,strict=True):
            ref = ref.cuda().float()
            x = logits(self.inst,[],ids).float()
            labels = torch.tensor([ids[1:]],device='cuda')
            seed = seed_for(VERSION,'lapd',self.family,run,r['qid'],r['mode'])
            orig = Pair.stats(self,ref,x,labels,seed)
            extra = moments(ref,x,labels)
            output.append(dict(**r,targets=len(ids)-1,seed=seed,**orig,moments=extra))
            del ref,x,labels
        self.inst.cpu()
        return output

    def process(self,run):
        dest = WORK/'scores'/self.family/run
        dest.mkdir(parents=True,exist_ok=True)
        docs = list(documents(run))
        start = time.monotonic()
        n = 0
        for i in range(0,len(docs),160):
            path = dest/f'{i:05d}.jsonl'
            part = docs[i:i+160]
            if path.exists():
                with path.open() as f:
                    output = list(map(json.loads,f))
                assert [(r['qid'],r['mode']) for r in output]==[(r['qid'],r['mode']) for r,t in part]
            else:
                output = self.score(run,[(r,self.encode(t)) for r,t in part])
                save(path,''.join(json.dumps(r,allow_nan=False)+'\n' for r in output))
            n += len(output)
            if run=='warm':
                for r in output:
                    assert abs(r['moments']['fast']['z']-r['fast'])<.001
            status = dict(run=run,family=self.family,done=n,target=len(docs),complete=n==len(docs),
                          elapsed=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            save(REPORT/f'{run}_{self.family}_scoring.json',json.dumps(status,indent=2))
            print(self.family,run,n,len(docs),round(status['elapsed'],1),round(status['peak_gib'],2),flush=True)
        assert n>0


def run(family,runs):
    lock(REPORT/'scoring_config.json',dict(protocol=sha(REPORT/'protocol.json'),
         scripts={p:sha(Path(p)) for p in ('h1_score.py','moments.py','../p01d/m2_templates.py',
                                          '../p01/whitebox.py','../p01/deploy.py')}))
    scorer = Scorer(family)
    for name in runs:
        scorer.process(name)


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:])
