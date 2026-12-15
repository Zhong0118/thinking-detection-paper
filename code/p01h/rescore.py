"""Four statistics on the same G texts. Stage the pair on one GPU in turn."""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from audit import G_ROOT, G_SIG, REPORT
from common import MODELS, ROOT, save
import g_run as g
from m2_templates import FAMILIES, logits
from moments import moments
from text_ops import clean,window


def documents():
    work = G_ROOT/'private'
    assert g.f.digest(g.f.read(work/'protocol.json')) == G_SIG
    for r in g.split(work):
        if r['role']!='formal':
            continue
        for gen in 'QS':
            pair = [g.read_body(work,r,gen,m,G_SIG) for m in g.MODES]
            if all(v['audit']['eligible'] for v in pair):
                for mode,v in zip(g.MODES,pair):
                    yield dict(dataset=r['dataset'],domain=r['domain'],qid=r['qid'],gen=gen,mode=mode), window(clean(v['answer'])[0],150)


@torch.inference_mode()
def score(family):
    paths = [(MODELS if family=='S' else ROOT/'models/p01')/n for n in FAMILIES[family]]
    bt,tok = [AutoTokenizer.from_pretrained(p,local_files_only=True) for p in paths]
    docs = []
    for r,text in documents():
        ids = tok.encode(text,add_special_tokens=False)
        assert ids == bt.encode(text,add_special_tokens=False)
        docs.append((r,ids))
    start = time.monotonic()
    base,inst = [AutoModelForCausalLM.from_pretrained(p,dtype=torch.bfloat16,
                 local_files_only=True).eval() for p in paths]
    dest = REPORT.parent/'private'/('moments_'+family)
    dest.mkdir(exist_ok=True)
    # Host RAM holds only one chunk of Base logits. No logits go to disk.
    for i in range(0,len(docs),160):
        part = docs[i:i+160]
        path = dest/f'{i:04}.jsonl'
        base.cuda()
        refs = [logits(base,[],ids).cpu() for r,ids in part]
        base.cpu()
        inst.cuda()
        output = []
        for (r,ids),ref in zip(part,refs):
            x = logits(inst,[],ids)
            stats = moments(ref.cuda(),x,torch.tensor([ids[1:]],device='cuda'))
            output.append(json.dumps(dict(**r,targets=len(ids)-1,**stats),allow_nan=False))
        inst.cpu()
        del refs
        save(path,'\n'.join(output)+'\n')
        print(family,i+len(part),len(docs),round(time.monotonic()-start,1),
              round(torch.cuda.max_memory_allocated()/2**30,2),'GiB',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('families',nargs='+',choices=FAMILIES)
    for family in p.parse_args().families:
        score(family)
