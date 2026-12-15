"""CPU cross-check of analytic statistics against published code on complete G W150 texts."""
import os
from pathlib import Path

import torch
import g_run as g
from common import MODELS, table
from m2_templates import Pair, FAMILIES, AutoTokenizer, AutoModelForCausalLM, fast_stat
from moments import moments
from text_ops import clean, window, seed_for


@torch.inference_mode()
def run():
    work = g.BASE/'runs/P01g_A_v1/G_20261212T035659Z/private'
    sig = g.f.digest(g.f.read(work/'protocol.json'))
    sample = {}
    for r in g.split(work):
        key = r['dataset'], r['domain']
        if r['role'] == 'formal' and key not in sample:
            bodies = {(gen, mode):g.read_body(work,r,gen,mode,sig) for gen in 'QS' for mode in g.MODES}
            if all(x['audit']['eligible'] for x in bodies.values()):
                sample[key] = bodies
    paths = [MODELS/name for name in FAMILIES['S']]
    tok, bt = [AutoTokenizer.from_pretrained(p,local_files_only=True) for p in paths]
    # Use the same forward and official statistics as G. Only device and model dtype change.
    pair = Pair.__new__(Pair)
    pair.models = [AutoModelForCausalLM.from_pretrained(p, dtype=torch.float32,
                   local_files_only=True).eval() for p in paths]
    pair.stat = fast_stat()
    output = []
    for (ds,domain), bodies in sample.items():
        for (gen,mode), v in bodies.items():
            text = window(clean(v['answer'])[0],150)
            ids = tok.encode(text,add_special_tokens=False)
            assert ids == bt.encode(text,add_special_tokens=False)
            args = pair.forward([],ids)
            analytic = moments(*args)
            scores = pair.stats(*args,seed_for('H0',ds,domain,gen,mode))
            row = dict(dataset=ds,domain=domain,gen=gen,mode=mode,targets=len(ids)-1)
            for alg, stats in analytic.items():
                row.update({alg+'_'+k:v for k,v in stats.items()})
            for alg in ('lapd','fast'):
                row[alg+'_official'] = scores[alg]
                row[alg+'_diff'] = analytic[alg]['z']-scores[alg]
            print(ds,domain,gen,mode, row['fast_diff'],row['lapd_diff'],flush=True)
            output.append(row)
    table(Path(os.environ['H'])/'report/real_check.csv',output)


if __name__ == '__main__':
    run()
