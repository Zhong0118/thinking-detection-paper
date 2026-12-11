"""Historical prompt conflict/copy audit. No answer or question text leaves the school."""
import argparse, csv, hashlib, io, json, os, sys
from pathlib import Path
from collections import defaultdict
import numpy as np


def coverage(prefix,body,k):
    p=prefix.casefold().split()
    y=body.casefold().split()[:150]
    if len(y)<150:
        return None
    ngrams={tuple(p[j:j+k]) for j in range(len(p)-k+1)}
    cover={i for j in range(len(y)-k+1) if tuple(y[j:j+k]) in ngrams for i in range(j,j+k)}
    return len(cover)/len(y)


def count(base):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'p01'))
    from text_ops import SUFFIX
    src=base/'runs/P01d'
    groups=defaultdict(list)
    signature=hashlib.sha256()
    for ds in ('RAID','HC3'):
        tasks=[json.loads(s) for s in (src/f'splits/{ds}-S30.jsonl').read_text().splitlines()]
        if len({r['qid'] for r in tasks})!=30:
            raise ValueError("Invalid S30")
        for r in tasks:
            for mode in ('ON100','ON100-B'):
                stages=[]
                for part in ('plan','body'):
                    data=(src/'outline'/part/(r['qid']+'-'+mode+'.json')).read_bytes()
                    signature.update(hashlib.sha256(data).digest())
                    z=json.loads(data)
                    if z['qid']!=r['qid']:
                        raise ValueError('M4 identity mismatch')
                    stages.append(z)
                a,b=stages
                x,y=a['answer'],b['answer']
                valid=a['natural'] and b['natural']
                groups[ds,mode].append(dict(user_has_suffix=r['user'].endswith('\n\n'+SUFFIX),
                    both_natural=valid,exact_nonempty=bool(x.strip()) and x==y,
                    normalized_nonempty=bool(x.strip()) and ' '.join(x.split())==' '.join(y.split()),
                    prefix_words=len(x.split()),answer_words=len(y.split()),
                    own5=coverage(x,y,5),own3=coverage(x,y,3)))
    results=[]
    for (ds,mode),g in groups.items():
        row=dict(dataset=ds,mode=mode,n=len(g),source_sha256=signature.hexdigest())
        for k in ('user_has_suffix','both_natural','exact_nonempty','normalized_nonempty'):
            row[k]=sum(v[k] for v in g)
        for k in ('prefix_words','answer_words','own5','own3'):
            values=[v[k] for v in g if v[k] is not None and v['both_natural']]
            row[k+'_n']=len(values)
            row[k+'_median']=np.median(values) if values else None
        results.append(row)
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not a.out.resolve().is_relative_to(a.base.resolve()/'runs/P01e_A_v2'):
        raise ValueError("Use P01e_A_v2")
    rows=count(a.base)
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/'m4_old_copy.csv'
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
