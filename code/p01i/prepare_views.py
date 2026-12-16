"""Identity checks, private W150 manifests, immutable historical score crosswalk."""
from collections import Counter,defaultdict
import pyarrow.parquet as pq
from base_i import *
from prepare import plain
from h1 import VERSION,verify,tasks
from h1_decode import strip_echo
from h1_analyze import load_scores,ALGS
from h1_prompt_check import split
from text_ops import clean,window,seed_for
from text_views import render,anchor,features

def recover(people):
    found={}; failures=[]
    for p in sorted((B/'data/p01h/stack-exchange-preferences').rglob('*.parquet')):
        site=p.parent.name.split('.')[0]
        for batch in pq.ParquetFile(p).iter_batches(1024,columns=['qid','answers']):
            for row in batch.to_pylist():
                q=f"se-{site}-{row['qid']}"
                if q not in people:continue
                old=people[q]
                for a in row['answers']:
                    if a['answer_id']!=old['answer_id']:continue
                    if q in found or old['domain']!=site or plain(a['text'])!=old['human']:
                        failures.append(q)
                    found[q]=dict(file=str(p.relative_to(B)),html_sha= digest(a['text']),
                                  raw=render(a['text']),answer_id=old['answer_id'])
    failures+=sorted(people.keys()-found.keys())
    return found,failures

def main():
    log('prepare_start')
    h=get(H1/'report/protocol.json')
    assert verify()==h['inputs']
    frozen=get(P/'input_hashes.json')
    people={}
    for info in csvs(H/'report/external_manifest.csv'):
        name=info['file']
        if not name.startswith('SE-') or 'prompt' in name: continue
        assert info['revision']=='c7bda74048748f55749cd663c3d8d1025a841fd9'
        role=name.split('-')[-1].split('.')[0]
        for row in lines(H/'private'/name):
            assert row['qid'] not in people
            people[row['qid']]=dict(**row,mode=role,source_sha=info['sha256'])
    assert len(people)==8058
    found,fail=recover(people)
    print('same answer',len(found),'errors',len(fail))
    put(P/'identity_failures.json',fail)
    docs={}; cov=[]; meta=defaultdict(Counter); invalid=[]; excluded=[]
    def add(run,row,mode,legacy,raw,origin,extra):
        q=row['qid']; k=iid(run,q,mode)
        assert k not in docs
        w=window(legacy,150)
        assert w
        views={'legacy_h1':w,'flat_h1':' '.join(w.split())}
        assert w.split()==views['flat_h1'].split()
        info={}
        if raw is not None:
            a=anchor(raw)
            if a is None:
                assert run=='human'
                excluded.append(dict(key=k,role=mode,domain=row['domain'],words=len(clean(raw)[0].split())))
            else:
                pre,cleaned,info=a
                if run!='human':assert w==cleaned
                views.update(source_raw=pre,source_clean=cleaned)
                info['content_changed']=int(w.split()!=cleaned.split())
            info['full_raw_sha']=digest(raw)
        docs[k]=dict(run=run,qid=q,domain=row['domain'],mode=mode,source='SE',source_sha=origin,
                     legacy_full_sha=digest(legacy),texts=views,hashes={v:digest(t) for v,t in views.items()},
                     **info,**extra)
        for view,t in views.items():
            c=meta[run,mode,view]
            c.update(features(t));c.update(n=1,words=len(t.split()),chars=len(t),
                  same_as_h1=int(t==w),boundary=int(info.get('cross_boundary',0)),
                  content_changed=info.get('content_changed',0),removed=info.get('removed_chars',0))
    for q,r in people.items():
        f=found.get(q,{})
        add('human',r,r['mode'],r['human'],f.get('raw') if not fail else None,r['source_sha'],
            {k:v for k,v in f.items() if k!='raw'})
    roles=['calibration','human_test']
    shrink={role:sum(e['role']==role for e in excluded) for role in roles}
    sizes={role:sum(r['mode']==role for r in people.values()) for role in roles}
    assert list(sizes.values())==[5037,3021]
    source=not fail and all(shrink[t]<=.01*sizes[t] for t in roles)
    print('source enabled',source,'shrink',shrink)
    prompts={r['qid']:r for r in tasks() if r['source']=='SE'}
    assert len(prompts)==2018
    for run in RUNS:
        stat=defaultdict(Counter)
        seen=set()
        for p in sorted((H1/'private'/run).glob('*.json')):
            s=sha(p)
            assert frozen[str(p.relative_to(B))]==s
            for r in get(p)['outputs']:
                if r['source']!='SE':continue
                q,m=r['qid'],r['mode']
                assert r['run']==run and r['domain']==prompts[q]['domain'] and (q,m) not in seen
                seen.add((q,m))
                body,echo=strip_echo(r['answer'],prompts[q][run.split('-')[1]],'SE')
                assert clean(body)[0]==r['text'] and echo==r['echo']
                assert r['w150']==(window(r['text'],150) is not None)
                valid=r['valid'] and r['w150']
                flags=dict(requests=1,eligible=int(valid),short=int(not r['w150']),invalid=int(not r['valid']),
                           truncated=int(r['finish']=='length'),format_error=int(not r['framed']),
                           leak=int(r['leak']),echo=int(echo),refusal=int(r['refusal_flag']))
                stat[m].update(flags);stat[m]['trace_'+r['trace']]+=1
                if not valid:
                    invalid.append(dict(run=run,qid=q,mode=m,source_sha=s,trace=r['trace'],**flags))
                    continue
                assert not r['leak'] and r['framed']
                raw=body if source and not run.endswith('-2') else None
                add(run,r,m,r['text'],raw,s,dict(gen_sha=digest(r),trace=r['trace'],**flags))
        assert seen=={(q,m) for q in prompts for m in MODES}
        for m in MODES:cov.append(dict(source='SE',run=run,mode=m,**stat[m]))
        old=get(H1/'report'/f'{run}_progress.json')
        assert old['complete']
        for m in MODES:
            d=old['counts']['arXiv_'+m]
            cov.append(dict(source='arXiv',run=run,mode=m,requests=d['requests'],eligible=d['w150_valid'],
                            truncated=d['length_stop'],format_error=d['format_error'],refusal=d['refusal_flag']))
    records(P/'excluded.jsonl',excluded)
    records(P/'invalid.jsonl',invalid)
    table(R/'coverage.csv',cov)
    table(R/'preprocessing_audit.csv',[dict(run=r,mode=m,view=v,**c,
            **{a+'_rate':c[a]/c['n'] for a in ['newline','paragraph','marked','same_as_h1','boundary','content_changed']})
            for (r,m,v),c in meta.items()])
    # Legacy order must be the score-file order for humans, task order for prompts.
    order={};legacy={}
    for run in ['human',*RUNS]:
        scores=load_scores(run,'QLS')
        expected=[iid(run,q,m) for (src,d,q,m) in scores if src=='SE']
        assert set(expected)=={k for k,v in docs.items() if v['run']==run}
        if run=='human':
            for role in roles:order[role]=[k for k in expected if docs[k]['mode']==role]
        for f in 'QLS':
            n=0
            for p in sorted((H1/'private/scores'/f/run).glob('*.jsonl')):
                assert sha(p)==frozen[str(p.relative_to(B))]
                for r in lines(p):
                    if r['source']!='SE':continue
                    k=iid(run,r['qid'],r['mode'])
                    assert r['seed']==seed_for(VERSION,'lapd',f,run,r['qid'],r['mode'])
                    assert r['domain']==docs[k]['domain']
                    z=score_values(r,f)
                    ref=scores['SE',r['domain'],r['qid'],r['mode']]
                    assert np.array_equal([z[a+"_"+f] for a in ALGS],ref['QLS'.index(f)*6:('QLS'.index(f)+1)*6])
                    rec=legacy.setdefault(k,dict(scores={},reference={}))
                    assert f not in rec['reference']
                    rec['scores'].update(z)
                    rec['reference'][f]=dict(seed=r['seed'],targets=r['targets'],sha=digest(r))
                    n+=1
            assert n==len(expected)
    assert legacy.keys()==docs.keys()
    for gi,g in enumerate('QS'):
        order[g]=list(prompts)
        def keep(which,names):
            return [q for q in prompts if all(k in legacy and all(np.isfinite(legacy[k]['scores'][a]) for a in names)
                    for k in (iid(g+'-'+s,q,m) for s in which for m in MODES))]
        arms=['natural-1','bridge-1']
        four=keep(arms,NINE); six=keep(arms+['natural-2'],NINE)
        assert six==keep(arms+['natural-2'],OLD)
        assert (len(four),len(six))==[(1981,1971),(1910,1857)][gi]
        order[g+'4']=four;order[g+'6']=six
        domains=np.array([prompts[q]['domain'] for q in six])
        order[g+'fold']=dict(zip(six,split(domains,np.random.default_rng([20261214,gi,99])).tolist()))
    order['domains']={q:r['domain'] for q,r in prompts.items()}
    order['human_domains']={k:docs[k]['domain'] for role in roles for k in order[role]}
    for k in ('calibration','human_test','Q4','Q6','S4','S6'):
        lab=order['human_domains' if k in roles else 'domains']
        cov.append(dict(source='SE',run=k,mode='paired',eligible=len(order[k]),id_sha=digest(order[k]),
                        domains=dump(Counter(lab[q] for q in order[k]))))
    table(R/'coverage.csv',cov)
    put(P/'order.json',order)
    records(P/'documents.jsonl',docs.values())
    records(P/'legacy.jsonl',(dict(key=k,**v) for k,v in legacy.items()))
    tail=[]
    for name in legacy[order['calibration'][0]]['scores']:
        cc=np.array([legacy[k]['scores'][name] for k in order['calibration']])
        cut=np.quantile(cc,.98)
        for role in roles:
            ev=[legacy[e['key']]['scores'][name] for e in excluded if e['role']==role]
            tail.append(dict(det=name,role=role,excluded=len(ev),total=sizes[role],old_q98=cut,
                             above=sum(x>cut for x in ev),ties=sum(x==cut for x in ev)))
    table(R/'excluded_tail.csv',tail)
    put(R/'samples.json',dict(source_allowed=source,identical_human=len(found) if not fail else None,
        failed_ids=len(fail),shrink=shrink,sizes=sizes,exclusions=[{a:v for a,v in x.items() if a!='key'} for x in excluded],
        private_sha={p:sha(P/p) for p in ('order.json','legacy.jsonl','documents.jsonl','invalid.jsonl','excluded.jsonl')},
        files={p:sha(Path(p)) for p in ['text_views.py','prepare_views.py','base_i.py']}))
    log('prepare_ok',documents=len(docs))
    print(len(docs),'valid inputs')
if __name__=='__main__':main()
