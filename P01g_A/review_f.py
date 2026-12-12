"""Offline check of commit 821d6dd aggregates, no university data required. Python 3.10+."""
import csv, hashlib, json, sys
from pathlib import Path
from statistics import mean
from itertools import product
root=Path(sys.argv[1]).resolve()
ex=root/'runs/P01f_A_v1/F_20261211T182433Z/export_full_265eb06bb886997b'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(x):
    if not x: raise ValueError('aggregate mismatch')
def tab(name):
    with (ex/(name+'.csv')).open(newline='') as h: return list(csv.DictReader(h))
def val(t,field='estimate',**args):
    matches=[r for r in t if all(r[k]==str(v) for k,v in args.items())]
    check(len(matches)==1)
    return float(matches[0][field])
check(sha(ex/'SHA256SUMS')=='bb1359a5c467edb103565370cc86f44d501fd787243db01cd5b757ebd12f6e27')
hashes=[r.split('  ') for r in (ex/'SHA256SUMS').read_text().splitlines()]
check(len(hashes)==20 and all(sha(ex/p)==h for h,p in hashes))
source=json.loads((ex/'provenance.json').read_text())['code_sha256']
check(len(source)==12 and all(sha(root/'code/p01f'/k)==v for k,v in source.items()))
cs,ct,mg,par=[tab('joint/joint_'+s) for s in ('cells','contrasts','margins','parity')]
check(len(par)==720 and all(r['passed']=='1' and abs(float(r['actual'])-float(r['reference']))<=1e-9 for r in par))
print('Manifest 20/20, code 12/12. Stored parity rows 720/720.')
both=['RAID','HC3']
def bycell(t,f,alg,sc,ds,**kw):
    return val(t,f,dataset=ds,context='P0',cohort='M2',algorithm=alg,scorer=sc,**kw)
print('P0 W150 target 1%  |  OFF%   ON%  delta_pp   OFF/IQR   shift/IQR')
for a,s in product(('lapd','fast'),'QL'):
    C=lambda k:mean(bycell(cs,k,a,s,d,held='original',metric='TPR_1pct') for d in both)*100
    M=lambda k:mean(bycell(mg,'mean',a,s,d,target=.01,series=k)/
                    bycell(mg,'cal_iqr',a,s,d,target=.01,series=k) for d in both)
    print(a,s,*[round(C(k),4) for k in ('off','on','delta')],round(M('OFF'),4),round(M('ON_minus_OFF'),4))
num=0
for r in ct:
    if r['context'] not in ('P0','P1a') or r['external'] not in ('L','S'):continue
    data=[r['dataset']] if r['dataset']!='equal' else both
    def estimate(d):
        c=dict(dataset=d,**{k:r[k] for k in ('held','cohort','context','metric')})
        def G(a):
            return sum(w*(val(cs,'on',**c,algorithm=a,scorer=s)-val(cs,'off',**c,algorithm=a,scorer=s)) for s,w in (('Q',1),(r['external'],-1)))
        l,f=G('lapd'),G('fast')
        return dict(J=f-l,G_lapd=l,G_fast=f)[r['contrast']]*(100 if r['units']=='pp' else 1)
    check(abs(float(r['estimate'])-mean(estimate(d) for d in data))<1e-9)
    num+=1
print('Direct G/J point estimates from absolute cells:',num)
for context in ('P0','P1a'):
    print('F4',context,[val(ct,k,dataset='equal',context=context,cohort='M3',metric='TPR_1pct',
        held='original',contrast='J',external='S_minus_L') for k in ('estimate','lo','hi')])
dec=tab('mechanism/f8_decomposition')
for a in ('lapd','fast','w1'):
    for arm in ('think','plan'):
        rows=[r for r in dec if r['mask']=='masked' and r['algorithm']==a and r['arm']==arm and r['dataset']=='all']
        x={r['metric']:float(r['mean']) for r in rows}
        check(abs(x['O']-x['X']-x['M'])<1e-9)
        print('F8',a,arm,'O-B, X-B, M',*[round(v,5) for v in (x['O']-x['B'],x['X']-x['B'],x['M'])])
vis=tab('summary/visible_f9')
for d in [*both,'equal']:
    fn=lambda det:val(vis,dataset=d,metric='TPR',contrast='think_minus_plan',detector=det)
    l=fn('lapd_Q')-fn('lapd_L')
    f=fn('fast_Q')-fn('fast_L')
    check(abs(f-l-fn('J_QL'))<1e-9)
    print('F9',d,'G_lapd, G_fast, J, S2',*[round(v,5) for v in (l,f,f-l,fn('S2'))])
print('Aggregate arithmetic only. No access to private draws, text or school.')

