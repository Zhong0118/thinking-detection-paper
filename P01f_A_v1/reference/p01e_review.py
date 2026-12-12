#!/usr/bin/env python3
"""Independent, read-only public-table review for Zhong0118/thinking-detection-paper.
Run python3 -B p01e_review.py /path/to/repo at de8deeb44e4ccfa3c7007ab7c03e213e650acd0f.
Python >= 3.8, no imports from the repository. No network or write operations.
Units: pp for differences in rates, raw scale for AUROC and M.
No per-question private scores are loaded. No new interval estimation is performed.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from itertools import product

def require(cond, reason):
    if not cond:
        raise ValueError(str(reason))

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def one(rows, **keys):
    matches = [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]
    require(len(matches)==1, (keys, len(matches)))
    return matches[0]

def verify(path, expected):
    raw=path.read_bytes()
    lf=raw.replace(b'\r\n', b'\n')
    require(any(hashlib.sha256(b).hexdigest()==expected for b in
                (raw,lf,lf.replace(b'\n',b'\r\n'))), f"Hash mismatch: {path}")

def count(rate,n):
    v=float(rate)*n
    require(abs(v-round(v))<1e-7 and 0<=v<=n, (rate,n))
    return round(v)

DS=('RAID','HC3')
ALG=('lapd','fast')
def validate(root, d, old):
    verify(d/'SHA256SUMS','a27bf3eacb1ddcd142c706df83c25406ccd9fe9bff294587926a06aef652e0cf')
    members=(d/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    require(len(members)==48,"Unexpected export")
    for line in members:
        expected,name=line.split(None,1)
        verify(d/name,expected)
    code=json.loads((d/'provenance.json').read_text(encoding='utf8'))['code_sha256']
    for name,expected in code.items():
        verify(root/'code'/'p01e'/name, expected)
    src=read(d/'tables/inputs.csv')
    for name in ('m2_template_decomp.csv','m3_cross_matrix.csv'):
        verify(old/name,one(src,file=name)['source_hash'])
    parity=read(d/'a1/a1_parity.csv')
    require(len(parity)==238 and all(r['within_tolerance']=='1' for r in parity),'parity')
    print(f"Checked {len(members)} exported files and {len(code)} code hashes. Exported parity flags: {len(parity)} passed.")

def check_a1(d):
    cells=read(d/'a1/a1_cells.csv')
    results=read(d/'a1/a1_contrasts.csv')
    require(len(cells)==32 and len(results)==54,"A1 dimension")
    vals={}
    for r in cells:
        n=int(r['n'])
        key=tuple(r[k] for k in ('dataset','algorithm','arm','generator','scorer'))
        require(key not in vals,key)
        vals[key]=100*(count(r['on'],n)-count(r['off'],n))/n
        require(abs(vals[key]-100*float(r['delta']))<1e-8,key)
    est={}
    for ds,alg in product(DS,ALG):
        def diff(g,other,arm='M3'):
            return vals[ds,alg,arm,g,g]-vals[ds,alg,arm,g,other]
        tmp={arm+'_'+g+'_own_minus_'+f:diff(g,f,arm) for arm,g,f in
             [('M3','Q','S'),('M3','S','Q'),('M3','Q','L'),('M3','S','L'),('M2','Q','L')]}
        tmp['M3_I']=(diff('Q','S')+diff('S','Q'))/2
        for label,v in tmp.items():
            est[ds,alg,label]=v
    for label in sorted({k[2] for k in est}):
        for alg in ALG:
            est['equal',alg,label]=mean(est[ds,alg,label] for ds in DS)
        for ds in (*DS,'equal'):
            est[ds,'fast_minus_lapd',label]=est[ds,'fast',label]-est[ds,'lapd',label]
    print("\nP1a 1%, all 54 point estimates reconstructed from 32 cells (pp)")
    for (ds,alg,label),v in est.items():
        require(abs(v-float(one(results,dataset=ds,algorithm=alg,contrast=label)['estimate_pp']))<1e-8,(ds,alg,label))
    for label in sorted({k[2] for k in est}):
        print(label,*(f"{alg}={est['equal',alg,label]:+.4f}" for alg in (*ALG,'fast_minus_lapd')))
    return est

def m2(old, est):
    full=read(old/'m2_template_decomp.csv')
    sub=read(old/'m3_cross_matrix.csv')
    diff={}
    print("\nFull M2 at P0 1%, Qwen generator, equal weights. Rates in %")
    print("algorithm scorer OFF ON change held_FPR")
    for context,alpha in product(('P0','P1a'),(.01,.005)):
        for alg,sc in product(ALG,'QL'):
            metrics=[]
            for ds in DS:
                k=dict(dataset=ds,context=context,target=alpha,algorithm=alg)
                w=one(full,family=sc,**k)
                r=one(sub,generator='Q',scorer=sc,**k)
                require(abs(float(w['threshold'])-float(r['threshold']))<1e-10,k)
                require(abs(float(w['fpr'])-float(r['held_fpr']))<1e-10,k)
                n,h=int(w['n']),int(r['common'])
                require((n,h)==((299,59) if ds=='RAID' else (300,60)),k)
                a,b=[count(w[x],n) for x in ('off','on')]
                c,e=[count(r[x],h) for x in ('off','on')]
                require(0<=a-c<=n-h and 0<=b-e<=n-h,k)
                metrics.append((a/n,b/n,(b-a)/n,float(w['fpr'])))
                # M3 uses the same Q-generator base cache and is nested in M2.
                # Subtract counts within each cell. Never subtract two percentages.
                for tag,v in (('599',(b-a)/n),('119',(e-c)/h),('480',((b-e)-(a-c))/(n-h)),
                              ('avgTPR',float(w['avg_tpr_on'])-float(w['avg_tpr_off'])),
                              ('AUROC',float(w['auc_on'])-float(w['auc_off']))):
                    diff[context,alpha,ds,alg,sc,tag]=v if tag=='AUROC' else v*100
            if context=='P0' and alpha==.01:
                print(alg,sc,*(f"{100*mean(x):.4f}" for x in zip(*metrics)))
    print("\nQwen generator. Q-L is a contrast of ON-minus-OFF changes.")
    print("context  target sample/metric  LAPD_Q-L  Fast_Q-L  diff_RAID diff_HC3 diff_equal")
    for ctx,alpha in product(('P0','P1a'),(.01,.005)):
        for tag in ('599','119','480','avgTPR','AUROC'):
            if alpha!=.01 and tag in ('avgTPR','AUROC'):
                continue
            def gap(ds,alg):
                return diff[ctx,alpha,ds,alg,'Q',tag]-diff[ctx,alpha,ds,alg,'L',tag]
            g=[mean(gap(ds,alg) for ds in DS) for alg in ALG]
            dd=[gap(ds,'fast')-gap(ds,'lapd') for ds in DS]
            if ctx=='P1a' and alpha==.01 and tag in ('599','119'):
                label=('M2' if tag=='599' else 'M3')+'_Q_own_minus_L'
                require(abs(mean(dd)-est['equal','fast_minus_lapd',label])<1e-8,label)
            print(ctx,f"{alpha:.1%}",tag,*(f"{x:+.6f}" for x in (*g,*dd,mean(dd))))
    print("480 is a post-hoc complement under a shared calibration, not independent validation.")

def additional(d):
    print("\nM4 paired differences: observed means and existing 95% intervals")
    rows=read(d/'m4-summary/m4_effects.csv')
    for ds,mask,alg in product(('all',*DS),(True,False),(*ALG,'w1')):
        query=dict(pool='paired',dataset=ds,masked=mask,algorithm=alg)
        a,b,t=[one(rows,metric=m,**query) for m in ('think','plan','think_minus_plan')]
        require(abs(float(a['mean'])-float(b['mean'])-float(t['mean']))<1e-9,query)
        print(ds,mask,alg,*(f"{float(t[k]):.4f}" for k in ('mean','lo','hi')))
    print("\nS2 RAID news self. Window, n, held FP/n, TPR and AUROC in OFF/25/50/100 order")
    rows=read(d/'s2/supervised_S2_RAID.csv')
    for w in ('W150','W300','full'):
        r=one(rows,cohort='same_ids_dose',domain='news',protocol='self',window=w)
        print(w,r['n'],r['held_fp']+'/'+r['n_test'],*(f"{float(r[m+'_'+k]):.5f}" for k in ('tpr','auc') for m in ('OFF','ON25','ON50','ON100')))
    print("S2 RAID all, same_ids_windows pooled: OFF TPR, ON TPR, delta pp, delta AUROC")
    for w in ('W150','W300','full'):
        r=one(rows,cohort='same_ids_windows',domain='ALL',protocol='pooled',window=w)
        print(w,*(f"{float(r[k]):.5f}" for k in ('OFF_tpr','ON100_tpr','delta_tpr_pp','delta_auc')))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository",type=Path,nargs="?",default=Path.cwd())
    root=parser.parse_args().repository
    out=root/'runs/P01e_A_v2/A2_20261211T165300Z/export_full_1eb22756e0f84384'
    old=root/'runs/P01d_min_gate'
    validate(root,out,old)
    estimates=check_a1(out)
    m2(old,estimates)
    additional(out)

if __name__=="__main__":
    main()
