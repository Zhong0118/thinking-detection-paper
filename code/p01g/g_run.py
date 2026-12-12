"""P01g-A school adapter. Install as code/p01g, call via school.sh. Offline only."""
import argparse
import json
import os
import re
from pathlib import Path
import numpy as np
import guard as f
import g_stats as st
from g_stats import DS, MODES, require as check
from text_ops import clean,window,seed_for

BASE=f.BASE
HERE=Path(__file__).resolve().parent
OLD=BASE/'runs/P01f_A_v1/F_20261211T182433Z/export_full_265eb06bb886997b'
MANIFEST='bb1359a5c467edb103565370cc86f44d501fd787243db01cd5b757ebd12f6e27'

def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]

def cache(path,key,fn=None):
    if not path.exists():
        check(fn is not None,'missing cache '+path.parent.name)
        value=fn()
        path.parent.mkdir(exist_ok=True,parents=True)
        f.write(path,dict(key=key,value=value,sha=f.digest(value)))
    z=f.read(path)
    check(z['key']==key and z['sha']==f.digest(z['value']),'stale record')
    return z['value']

def lock(root):
    work=root/'private'
    check(f.sha(OLD/'SHA256SUMS')==MANIFEST,'F manifest changed')
    for line in (OLD/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ')
        check(f.sha(OLD/p)==h,'F export drift')
    repo=HERE.parents[1]
    f.source_check(repo)
    for name,h in f.read(OLD/'provenance.json')['code_sha256'].items():
        check(f.sha(repo/'code/p01f'/name)==h,'F source drift')
    f.inputs(BASE,'joint')
    files={'split':f.sha(work/'split.jsonl'),'off90':f.sha(work/'off90.json')}
    files.update({p.name:f.sha(p) for p in sorted(HERE.iterdir()) if p.suffix in ('.py','.sh','.json')})
    for s in 'QLS':
        scope='matrix' if s=='S' else 'base'
        files[s]=f.fileset(BASE,[f'runs/P01d/scores/{scope}/{s}/{d}/P0' for d in DS])
    check(f.read(OLD/'stage_status.json')['all_requested_stages_ok'],'F status')
    f.freeze(work/'protocol.json',files)
    return f.digest(files)

def fingerprint(fam,root):
    if fam!='S': return f.model_check(BASE,fam.lower(),root)
    model=BASE/'models/p01d'
    paths={k+'/'+p.name:p for k in ['SmolLM3-3B','SmolLM3-3B-Base'] for p in (model/k).iterdir()
           if p.is_file() and p.suffix in ('.safetensors','.bin','.json','.txt','.model','.jinja')}
    check(all(any(k.startswith(n+'/') and k.endswith('.safetensors') for k in paths)
              for n in ('SmolLM3-3B','SmolLM3-3B-Base')),'Smol local weights')
    val={k:f.sha(p) for k,p in paths.items()}
    f.freeze(root/'private/model_s.json',val)
    return f.digest(val)

def split(work):
    rows=lines(work/'split.jsonl')
    check(len({r['qid'] for r in rows})==len(rows),'qid repeat')
    for r in rows:
        check(r['dataset'] in DS and r['role'] in ('warm','formal','calibration','human_test') and
              re.fullmatch('[a-zA-Z0-9_-]+',r['qid']),'bad split key')
        if r['role'] in ('warm','formal'): check(r.get('user','').strip(),'empty user')
    for d in DS:
        for role,n in [('formal',120),('warm',12)]:
            check(sum(r['dataset']==d and r['role']==role for r in rows)==n,'split size')
    return rows

def eligibility(raw,trace):
    text=raw['answer']
    shown=raw['raw_output']
    framed=shown.lstrip().startswith('<think>') and shown.count('<think>')==shown.count('</think>')==1
    leaked=any(x in text for x in ('<think>','</think>'))
    well=(framed if raw['condition']=='ON100' else not ('<think>' in shown or '</think>' in shown))
    w=window(clean(text)[0],150)
    ok=bool(raw['natural'] and well and w and not leaked)
    return dict(eligible=ok,natural=bool(raw['natural']),framed=bool(well),leaked=leaked,
                w150=bool(w),valid_trace=bool(raw['condition']=='ON100' and well and not leaked and
                    raw['natural'] and trace in ('short_text','long_text')),trace=trace)

def cachepath(work,r,g,m):
    return work/'bodies'/r['role']/g/m/(r['qid']+'.json')

def read_body(work,r,g,m,signature):
    raw=cache(cachepath(work,r,g,m),[signature,g,m,r['qid']])
    check((raw['dataset'],raw['domain'],raw['qid'],raw['condition'],raw['seed'])==
          (r['dataset'],r['domain'],r['qid'],m,seed_for('p01g-v1',g,r['qid'],m)), 'raw mismatch')
    check(raw['audit']==eligibility(raw,raw['audit']['trace']),'audit drift')
    return raw

def warm_decision(report,g):
    a=f.read(report/('warm_'+g+'.json'))
    check(a['generator']==g,'warm contract')
    return a['passed']

def gen(root,rows,g,phase,signature):
    import torch,generate,smol_audit as e
    from transformers import AutoTokenizer
    work=root/'private'
    rep=root/'report'
    check(torch.cuda.device_count()==1,'one card required')
    if phase=='formal': check(warm_decision(rep,g),'warm failed')
    model=fingerprint(g,root)
    if g=='S': generate.MODEL=BASE/'models/p01d/SmolLM3-3B'
    tok=AutoTokenizer.from_pretrained(generate.MODEL,local_files_only=True)
    eos=f.read(generate.MODEL/'generation_config.json')['eos_token_id']
    eos=eos if isinstance(eos,list) else [eos]
    selected=[r for r in rows if r['role']==phase]
    engine=None
    audit=[]
    fresh=0
    backend=(BASE/'runs/P01/backend.txt').read_text().strip() if g=='Q' else 'transformers'
    check(backend in ('vllm','transformers'),'unknown historical generation backend')
    f.freeze(work/('generation_'+g+'.json'),dict(model=model,backend=backend,params=generate.PARAMS,
               template=f.digest(tok.chat_template),signature=signature))
    for mode in MODES:
        limit=1024 if mode=='OFF' else 8192
        prefix=lambda r: (generate.chat(tok,r['user'],mode=='ON100') if g=='Q'
                          else e.prefix(tok,r['user'],mode,'default'))
        check(all(len(prefix(r))+limit<=12288 for r in selected),'generation context')
        for start in range(0,len(selected),4):
            group=selected[start:start+4]
            paths=[cachepath(work,r,g,mode) for r in group]
            ps=[prefix(r) for r in group]
            seeds=[seed_for('p01g-v1',g,r['qid'],mode) for r in group]
            if not all(p.is_file() for p in paths):
                if engine is None:
                    engine=generate.Engine(backend,12288,eos)
                    if backend=='transformers' and engine.model.generation_config.pad_token_id is None:
                        engine.model.generation_config.pad_token_id=eos[0]
                # For a partial batch after interruption, compare also the existing members.
                out=engine.batch(ps,seeds,limit)
                fresh+=len(out)
                for r,p,s,path,(ids,finish) in zip(group,ps,seeds,paths,out,strict=True):
                    raw=generate.unpack(tok,r,mode,(p,p,[]),None,ids,finish,eos)
                    raw['seed']=s
                    raw['audit']=eligibility(raw,e.classify(tok,raw['think_ids']))
                    check(cache(path,[signature,g,mode,r['qid']],lambda:raw)==raw,'replayed batch drift')
            for r,p in zip(group,ps):
                raw=read_body(work,r,g,mode,signature)
                rebuilt=generate.unpack(tok,r,mode,(p,p,[]),None,raw['generated_ids'],raw['finish_reason'],eos)
                check(all(k=='seed' or raw[k]==v for k,v in rebuilt.items()),'token reconstruction')
                check(e.classify(tok,raw['think_ids'])==raw['audit']['trace'],'trace reconstruction')
                audit.append(dict(dataset=r['dataset'],mode=mode,tokens=len(raw['think_ids']),**raw['audit']))
    rates=[]
    for ds in DS:
        for mode in MODES:
            z=[a for a in audit if (a['dataset'],a['mode'])==(ds,mode)]
            rates.append(dict(dataset=ds,mode=mode,n=len(z),median_trace_tokens=float(np.median([t['tokens'] for t in z])),
                     **{k:sum(t[k] for t in z) for k in ('natural','eligible','leaked','w150','valid_trace','framed')},
                     **{k:sum(t['trace']==k for t in z) for k in e.CLASSES}))
    ok=all(t['eligible']>=11 and not t['leaked'] and (t['mode']=='OFF' or t['valid_trace']>=10)
           for t in rates) if phase=='warm' else None
    f.freeze(rep/(phase+'_'+g+'.json'),dict(generator=g,passed=ok,phase=phase,by_group=rates,backend=backend))
    print(g,phase,'fresh',fresh,'quality',ok,flush=True)

def selected_gens(rep):
    check(warm_decision(rep,'Q'),'Q warm invalid')
    return 'QS' if warm_decision(rep,'S') else 'Q'

def people(rows,s):
    """Read the exact original human scores in retained subsets. Fail if a single key is missing."""
    from joint import need
    old=BASE/'runs/P01d/scores'/('matrix' if s=='S' else 'base')/s
    data={}
    for ds in DS:
        for p in sorted((old/ds/'P0').glob('*.jsonl')):
            for x in lines(p):
                if x['condition'] not in ('calibration','human_test'): continue
                q=x['qid']
                need(q not in data,'duplicate cached score')
                values=[float(x[a]) for a in st.ALGS]
                need(np.isfinite(values).all(),'bad human scores')
                data[q]=(ds,x['domain'],x['condition'],values)
    result={}
    for r in rows:
        if r['role'] not in ('calibration','human_test'): continue
        q=r['qid']
        need(data[q][:3]==(r['dataset'],r['domain'],r['role']),'human split drift')
        result[q]=data[q][3]
    return result

def scorepath(work,s,r,g,m):
    return work/'scores'/s/g/m/(r['qid']+'.json')

def score(root,rows,s,signature):
    from m2_templates import Pair
    import torch
    rep,work=root/'report',root/'private'
    gens=selected_gens(rep)
    check(s!='S' or gens=='QS','skip S if warm failed')
    check(torch.cuda.device_count()==(1 if s=='S' else 2),'explicit GPU count')
    key=fingerprint(s,root)
    f.freeze(work/('scorer_'+s+'.json'),dict(weights=key,signature=signature))
    pair=Pair(s)
    @torch.inference_mode()
    def compute(text,r,m):
        ids=pair.tok.encode(text,add_special_tokens=False)
        check(len(ids)>1 and ids==pair.bt.encode(text,add_special_tokens=False),'token mismatch')
        val=pair.stats(*pair.forward([],ids),seed_for('p01d-paired',r['dataset'],r['qid'],m,'W150'))
        values=[float(val[k]) for k in st.ALGS]
        check(np.isfinite(values).all(),'invalid score')
        return values
    hum=people(rows,s)
    err=[]
    for ds in DS:
        for role in ['calibration','human_test']:
            orig={r['qid']:r for r in lines(BASE/'runs/P01/splits'/(ds+'-'+role+'.jsonl'))}
            take=[r for r in rows if r['dataset']==ds and r['role']==role]
            for dom in sorted({r['domain'] for r in take}):
                r=min((r for r in take if r['domain']==dom),key=lambda r:r['qid'])
                q=r['qid']
                v=compute(window(orig[q]['cleaned'],150),r,role)
                err.append(float(np.max(np.abs(np.asarray(v)-hum[q]))))
    check(len(err)==8 and max(err)<=1e-4,'human anchor drift')
    n=fresh=0
    for r in rows:
        if r['role']!='formal': continue
        for g in gens:
            check(f.read(rep/('formal_'+g+'.json'))['phase']=='formal','generation incomplete')
            for m in MODES:
                raw=read_body(work,r,g,m,signature)
                if not raw['audit']['eligible']: continue
                text=window(clean(raw['answer'])[0],150)
                path=scorepath(work,s,r,g,m)
                fresh+=int(not path.exists())
                cache(path,[signature,s,g,m,r['qid'],f.digest(text)],lambda:compute(text,r,m))
                n+=1
    f.freeze(rep/('score_'+s+'.json'),dict(scorer=s,n=n,anchors=len(err),max_abs=max(err),algorithms=list(st.ALGS)))
    print('scorer',s,'new',fresh,'cached',n-fresh,'anchors',len(err),flush=True)


def dataset(root,rows,ds,gens,scorers,signature):
    work=root/'private'
    people_scores={s:people(rows,s) for s in scorers}
    rows=[r for r in rows if r['dataset']==ds]
    def human(role):
        rr=[r for r in rows if r['role']==role]
        return np.array([[v for s in scorers for v in people_scores[s][r['qid']]] for r in rr]),[r['domain'] for r in rr]
    ca,lc=human('calibration')
    ht,lh=human('human_test')
    check(len(ca)>0 and len(ht)>0,'no humans')
    ids=[r for r in rows if r['role']=='formal']
    ai=[]; labs=[]
    for r in ids:
        raw={(g,m):read_body(work,r,g,m,signature) for g in gens for m in MODES}
        if not all(t['audit']['eligible'] for t in raw.values()): continue
        per=[]
        for g in gens:
            modes=[]
            for m in MODES:
                key=f.digest(window(clean(raw[g,m]['answer'])[0],150))
                modes.append([v for s in scorers for v in cache(scorepath(work,s,r,g,m),
                             [signature,s,g,m,r['qid'],key])])
            per.append(modes)
        labs.append(r['domain'])
        ai.append(per)
    check(set(labs)=={r['domain'] for r in ids},'empty generation stratum, report incomplete')
    return np.array(ai),ca,ht,(labs,lc,lh)

def analyze(root,rows,signature,primary_only=False):
    from scipy.stats import binomtest
    rep=root/'report'
    work=root/'private'
    all_g=selected_gens(rep)
    # Freeze the primary Q sample regardless of Smol coverage. Use Q and S common
    # topics for every cross-generator contrast. Neither scope filters on trace length.
    groups=[('Q_available','Q','QL')]
    if 'S' in all_g and not primary_only: groups.append(('QS_common','QS','QLS'))
    cuts=f.read(work/'off90.json')
    for ix,(scope,gens,scorers) in enumerate(groups):
        for s in scorers:
            check(f.read(rep/('score_'+s+'.json'))['scorer']==s,'missing scoring step')
        pools={}; ns=[]; audit=[]
        for i,ds in enumerate(DS):
            x,c,h,labels=dataset(root,rows,ds,gens,scorers,signature)
            for d in sorted(set(labels[0])|set(labels[1])|set(labels[2])):
                n=sum(r['role']=='formal' and r['dataset']==ds and r['domain']==d for r in rows)
                ns.append(dict(dataset=ds,domain=d,assigned=n,paired=labels[0].count(d),
                               calibration=labels[1].count(d),test=labels[2].count(d)))
            det=[a+'_'+s for s in scorers for a in st.ALGS]
            for j,k in enumerate(det):
                lo,hi=np.quantile(c[:,j],[.25,.75])
                for protocol,cut in [('fpr1',np.quantile(c[:,j],.99)),
                                     ('fpr0.5',np.quantile(c[:,j],.995)),('old_Q_off90',cuts[ds].get(k))]:
                    if cut is None: continue
                    fp=int(sum(h[:,j]>cut))
                    ci=binomtest(fp,len(h)).proportion_ci(confidence_level=.95,method='exact')
                    for u,g in enumerate(gens):
                        v=x[:,u,:,j]
                        off,on=(v>cut).T
                        norm=lambda z:float(np.mean(z)/(hi-lo)) if hi>lo else None
                        audit.append(dict(dataset=ds,metric=protocol,detector=k,generator=g,cut=cut,
                             cal_n=len(c),test_n=len(h),fp=fp,fpr_fixed_lo_pct=100*ci.low,fpr_fixed_hi_pct=100*ci.high,paired=len(x),
                             off_hits=int(sum(off)),on_hits=int(sum(on)),lost=int(sum(off&~on)),
                             gained=int(sum(on&~off)),off_mean_margin_iqr=norm(v[:,0]-cut),
                             shift_iqr=norm(v[:,1]-v[:,0]),cal_ties=int(sum(c[:,j]==cut))))
            pools[ds]=st.simulate(x,c,h,labels,gens,scorers,cuts[ds],5000,[20261213,ix,i])
        results=list(st.results(pools,scope))
        check(sum(t['primary'] for t in results)==int(ix==0),'primary definition drift')
        for name,table in [('samples',ns),('cells',audit),('analysis',results)]:
            path=rep/(scope+'_'+name+'.csv')
            # Keep a completed report immutable when resuming.
            import tempfile
            with tempfile.TemporaryDirectory(dir=work) as d:
                tmp=Path(d)/path.name
                st.save(tmp,table)
                if path.exists(): check(f.sha(tmp)==f.sha(path),'report drift')
                else: tmp.rename(path)
        print('finished',scope,flush=True)
    f.freeze(rep/('primary_status.json' if primary_only else 'analysis_status.json'),dict(scopes=[k[0] for k in groups],seed=20261213,draws=5000,
        input_hash=signature,interval='paired pointwise percentile including refit, conditional on historical OFF90',
        reuse='Historical human calibration and evaluation sources. New generation only.'))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('stage',choices=['lock','warm','formal','score','primary','analysis'])
    ap.add_argument('family',nargs='?',choices=list('QLS'))
    a=ap.parse_args()
    root=a.root.resolve()
    check(root.parent==BASE/'runs/P01g_A_v1' and root==a.root and re.fullmatch('G_[0-9]{8}T[0-9]{6}Z',root.name)
          and str(BASE)==os.environ['BASE_DIR'],'RID path')
    rep,work=root/'report',root/'private'
    check(rep.resolve()==rep and work.resolve()==work,'linked work/report')
    meta=f.read(rep/'g0_audit.json')
    check(meta['status']=='verified' and meta['off90_sha256']==f.sha(work/'off90.json'),'G0 drift')
    check(f.read(work/'split_manifest.json')['split_sha256']==f.sha(work/'split.jsonl'),'split drift')
    check(a.stage=='lock' or (work/'protocol.json').exists(),'lock first')
    signature=lock(root)
    rows=split(work)
    if a.stage=='lock':
        f.freeze(rep/'lock.json',dict(signature=signature,inputs=f.read(work/'protocol.json'),
             main='Q_available / equal / fpr1 / Q_J_QL',seed=20261213,reps=5000))
    elif a.stage in ('warm','formal'):
        check(a.family in ('Q','S'),'only Q and S generate')
        gen(root,rows,a.family,a.stage,signature)
    elif a.stage=='score':
        check(a.family is not None,'choose scorer')
        score(root,rows,a.family,signature)
    else:
        analyze(root,rows,signature,a.stage=='primary')

if __name__=='__main__':
    main()
