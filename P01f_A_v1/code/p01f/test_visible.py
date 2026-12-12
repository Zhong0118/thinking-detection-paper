"""Synthetic tests for aggregate-only F9 and F11 reporting."""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import visible as v

def synthetic(stage,news_only=False):
    scores,tags,elig,subs,news={},{},{},{},{}
    clip={}
    for ds in ('RAID',) if news_only else v.DS:
        qs=[f"ai{i}" for i in range(8)]
        if not news_only:
            subs[ds]=qs
        if stage=='s2' and ds=='RAID':
            news[ds]=qs
        for w in v.WINS if ds=='RAID' and stage=='s2' else ('W150',):
            for c in v.HUM:
                for i in range(121):
                    q=c+str(i)
                    tags[ds,q]='news'
                    scores[ds,w,q,c]=[float(i)]*len(v.FAMILIES[stage])
            for i,q in enumerate(qs):
                tags[ds,q]='news'
                for j,c in enumerate(v.BODY if w=='W150' and not news_only else v.GEN):
                    k=(ds,w,q,c)
                    elig[k]='short' if i==0 and c=='PLAN-A' else 'ok'
                    if elig[k]=='ok':
                        scores[k]=[[130.,20.,150.,30.,120.][j]]*len(v.FAMILIES[stage])
                        clip[k]=0
    return (scores,tags,clip),(elig,subs,news,tags)

class VisibleChecks(unittest.TestCase):
    def test_auc_draws(self):
        rng=np.random.default_rng(13)
        x=rng.integers(6,size=(6,5,3))
        t=rng.integers(6,size=(9,3))
        ix=rng.integers(6,size=(10,6))
        it=rng.integers(9,size=(10,9))
        ref=x[ix][:,:,:,None,:]-t[it][:,None,None,:,:]
        expected=((ref>0)+.5*(ref==0)).mean(axis=(1,3))
        np.testing.assert_allclose(v.auc_batch(t,x,it,ix),expected)

    def test_paired_samples(self):
        x=np.array([[[1],[.1],[1.8],[.2],[.1]]]*4)
        cal=np.array([[.9]]*102)
        held=np.array([[.7],[.9],[1.]])
        z=v.bootstrap(x,cal,held,(['a','a','b','b'],['d']*102,['a']*3),32,99)
        self.assertEqual(z['FPR','human'][0,0],1/3)
        self.assertEqual(z['TPR','think'][0,0],.5)
        self.assertTrue(np.all(z['TPR','think_minus_plan']==.5))
        self.assertTrue(np.all(z['TPR','plan_minus_OFF']==-1))

    def test_recalibration_and_common_draws(self):
        cal=np.zeros((100,2))
        cal[-1:]=2
        x=np.ones((8,3,2))
        held=np.ones((30,2))
        z=v.bootstrap(x,cal,held,(['x']*8,['x']*100,['x']*30),128,1921)
        self.assertTrue(z['TPR','OFF'][:,0].std()>0)
        np.testing.assert_array_equal(z['TPR','OFF'][:,0],z['TPR','OFF'][:,1])
        self.assertTrue(np.all(z['TPR','B_minus_A']==0))

    def test_singleton_cache_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'x.json'
            x=v.cache_value(path,'v1',lambda k,t: ([1],0),(),None)
            self.assertEqual(x,v.cache_value(path,'v1',None,(),None))
            with self.assertRaises(ValueError):
                v.cache_value(path,'v2',None,(),None)
            path.write_text(path.read_text().replace('[1]','[9]'))
            with self.assertRaises(ValueError):
                v.cache_value(path,'v1',None,(),None)

    def test_joint_direction_and_units(self):
        methods=['fast_L','fast_Q','S2','lapd_Q','lapd_L']
        v0=np.tile([.01,.02,.99,-.03,.02],(8,1))
        tab=v.table(methods,dict(task='F9',dataset='equal'),{
            ('TPR','think_minus_plan'):v0,('AUROC','think_minus_plan'):v0})
        j=[r for r in tab if r['detector']=='J_QL']
        self.assertEqual([r['units'] for r in j],['pp','auc'])
        np.testing.assert_allclose([r['estimate'] for r in j],[6,.06])
        self.assertTrue(all(r['lo']==r['hi']==r['estimate'] for r in j))

    def test_joint_and_partial_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=SimpleNamespace(out=Path(tmp),reps=43,seed=21,news_only=False)
            def load(name):
                with (a.out/f"visible_{name}.csv").open() as f:
                    return list(csv.DictReader(f))
            with patch.object(v,'acquire',side_effect=lambda args,stage,_:synthetic(stage,args.news_only)):
                v.summary(a,['q','l','s2'])
                equal=[r for r in load('f9') if r['dataset']=='equal' and r['metric']=='TPR' and r['contrast']=='think_minus_OFF' and r['detector']!='J_QL']
                self.assertEqual(len([r for r in load('f9') if r['detector']=='J_QL']),18)
                self.assertEqual(len(equal),5)
                self.assertTrue(all(float(z['estimate'])==-50 and int(z['n'])==14 for z in equal))
                self.assertEqual({z['window'] for z in load('f11')},set(v.WINS))
                self.assertEqual({z['paired_n'] for z in load('coverage') if z['task']=='F11'},{'8'})
                v.summary(a,['q'])
                self.assertEqual(load('f11')[0]['status'],'no_completed_s2')
                a.news_only=True
                v.summary(a,['s2'])
                self.assertEqual(load('f9')[0]['status'],'news_only_no_M4')
                self.assertTrue(all(r['detector']=='S2' for r in load('f11')))

if __name__=='__main__':
    unittest.main()

