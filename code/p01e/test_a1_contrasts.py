"""CPU-only fixtures. No school or model dependency."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import a1_contrasts as a


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_fixture(base):
    run = base/'runs/P01d'
    report = run/'report'
    report.mkdir(parents=True)
    a.save(report,'primary_algorithm.json',dict(primary='lapd',secondary='fast',context='P1a',
         fpr=.01,window='W150',dataset_weights=[.5,.5]))
    contracts = []
    for s in ('Q','L'):
        for scope in ('base','smolgen'):
            digest = write_lines(run/f'audit/contracts/{s}_{scope}.json',[{'model':s}])
        contracts.append(dict(family=s,shared_contexts=['P1a'],m2_contract_sha256=digest,m3_contract_sha256=digest))
    a.save(report,'m2_m3_cache_audit.json',contracts)
    valid, m2, m3, frozen = [], [], [], []
    for ds in a.DATASETS:
        names = dict(test=['x','y','z'],calibration=['c','d'],human_test=['h','i'])
        for split,ids in names.items():
            write_lines(base/f'runs/P01/splits/{ds}-{split}.jsonl', [dict(qid=q,domain='domain') for q in ids])
        digest=write_lines(run/f'splits/{ds}-S60.jsonl',[dict(qid=q,domain='domain') for q in ['x','y']])
        frozen.append(ds+'-S60.jsonl '+digest)
        for f in a.SCORERS:
            for g in ('Q','S'):
                scope = 'smolgen' if g=='S' else ('matrix' if f=='S' else 'base')
                ids = names['test'] if scope=='base' else ['x','y']
                recs = []
                if g=='Q':
                    for c in ('calibration','human_test'):
                        recs += [dict(qid=q,domain='domain',condition=c,lapd=.5,fast=.5) for q in names[c]]
                for c in a.MODES:
                    for ctx in (['P0','P1a'] if f=='L' else ['P0','P1a','P1b']):
                        valid.append(dict(dataset=ds,scorer=f,context=ctx,generator=g,mode=c,n=2,excluded='{}'))
                    for q in ids:
                        hit = g=='Q' and c=='ON100'
                        recs.append(dict(qid=q,domain='domain',condition=c,
                                         lapd=.25 if hit and f=='Q' else 1,
                                         fast=.25 if hit and f=='S' else 1))
                write_lines(run/f'scores/{scope}/{f}/{ds}/P1a/00000.jsonl',recs)
                for alg in a.ALGS:
                    miss=int(g=='Q' and ((alg=='lapd' and f=='Q') or (alg=='fast' and f=='S')))
                    common = dict(dataset=ds,context='P1a',target=.01,algorithm=alg,
                                  off=1,on=1-miss,delta=-miss,threshold=.5)
                    m3.append(dict(**common,scorer=f,generator=g,held_fpr=0,common=2,metric='',value=''))
                    if scope=='base':
                        m2.append(dict(**common,family=f,n=3,n_cal=2,n_test=2,fpr=0,fp=0))
    (report/'frozen_prompts.md').write_text('\n'.join(frozen),encoding='utf8')
    for ds in (*a.DATASETS,'equal'):
        for alg in a.ALGS:
            q=-1 if alg=='lapd' else 1
            vals={'I':q/2,'Q_own_minus_S_delta':q,'S_own_minus_Q_delta':0,
                  'Q_own_minus_L_delta':min(q,0),'S_own_minus_L_delta':0}
            for name,val in vals.items():
                row=dict.fromkeys(m3[0],'')
                row.update(dataset=ds,algorithm=alg,target=.01,context='P1a',metric='TPR_'+name,value=val)
                m3.append(row)
    for fname,rows in [('m3_valid',valid),('m2_template_decomp',m2),('m3_cross_matrix',m3)]:
        a.save(report,fname+'.csv',rows)


class TestA1(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out = base/'runs/P01e/report'
            make_fixture(base)
            a.run(base,out,reps=40)
            checks = json.loads((out/'a1_run.json').read_text())
            self.assertEqual(checks['point_checks'],238)
            rows=list(a.csv.DictReader((out/'a1_contrasts.csv').read_text().splitlines()))
            r=a.one(rows,dataset='equal',contrast='M3_I',algorithm='fast_minus_lapd')
            self.assertEqual((float(r['estimate_pp']),float(r['lo_pp']),float(r['hi_pp'])),(100,100,100))
            r=a.one(rows,dataset='RAID',contrast='M2_Q_own_minus_L',algorithm='lapd')
            self.assertEqual(float(r['estimate_pp']),-100)
            with self.assertRaisesRegex(ValueError,'protected'):
                a.run(base,base/'runs/P01d/report',reps=40)
            path=base/'runs/P01d/scores/base/Q/HC3/P1a/00000.jsonl'
            rows=[json.loads(s) for s in path.read_text().splitlines()]
            rows[-1]['lapd']=1
            write_lines(path,rows)
            with self.assertRaisesRegex(ValueError,'point mismatch'):
                a.run(base,base/'fresh',reps=10)
            self.assertFalse((base/'fresh/a1_contrasts.csv').exists())
            write_lines(path,rows+[rows[0]])
            with self.assertRaisesRegex(ValueError,'duplicate'):
                a.run(base,base/'fresh',reps=10)

    def test_paired_calibration_and_strata(self):
        labels=['x','y','x','y','y']
        ix=a.draw(labels,np.random.default_rng(5),128)
        np.testing.assert_array_equal((np.array(labels)[ix]=='x').sum(1),np.full(128,2))
        seed=np.random.default_rng(12)
        def same(x):
            return np.stack([x,x],axis=-1)
        cal=same(seed.normal(size=(5,3)))
        held=same(seed.normal(size=(5,3)))
        arms={k:labels for k in ('M3','M2','cal','held')}
        ai={(arm,g,f):same(seed.normal(size=(5,2))) for arm in a.ARMS for g in 'QS' for f in a.SCORERS}
        hist=a.simulate(cal,held,ai,arms,80,41)
        self.assertGreater(hist['M3','Q','Q'][:,0,0].std(),0)
        np.testing.assert_array_equal(hist['M3','Q','Q'][:,:2],hist['M2','Q','Q'][:,:2])
        for v in a.contrasts(hist).values():
            np.testing.assert_array_equal(v[:,0],v[:,1])
        same_alg=[r for r in a.contrast_rows('RAID',a.contrasts(hist)) if r['algorithm']=='fast_minus_lapd']
        self.assertTrue(all(r['lo_pp']==r['hi_pp']==0 for r in same_alg))


if __name__=='__main__':
    unittest.main()
