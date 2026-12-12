import unittest
import numpy as np
from pathlib import Path
import tempfile
from unittest.mock import patch
import g_run as r
import g_stats as s

class Core(unittest.TestCase):
    def test_sign(self):
        arr=np.array([[[-17.5,-4.2,2.2,-1.8,5,6],[0,1,0,3,0,4]]])
        z=s.interactions(arr,'QS','QLS')
        self.assertAlmostEqual(z['Q_J_QL'][0],17.3)
        self.assertAlmostEqual(z['S_J_QL'][0],-2)
        self.assertAlmostEqual(z['Q_minus_S_J_QL'][0],19.3)
        self.assertAlmostEqual(z['K_diagonal'][0],(12.3+3)/2)
    def test_ceiling(self):
        # Strictly larger drop in fast_Q without crossing its threshold.
        x=np.tile([[[2,5,2,3],[.5,3,2,3]]],(6,1,1,1)).astype(float)
        c=np.ones((30,4)); h=np.ones((12,4))
        labs=[np.zeros(len(t)) for t in (x,c,h)]
        cuts=dict(lapd_Q=1,fast_Q=4,lapd_L=1,fast_L=1)
        z=s.simulate(x,c,h,labs,'Q','QL',cuts,36,27)
        self.assertTrue(np.allclose(z['fpr1','Q_J_QL','pct_or_pp'],100))
        self.assertEqual(z['old_Q_off90_minus_fpr1','Q_J_QL','pp'][0],-100)
        self.assertEqual(z['Pr_down_half_ties','Q_lapd_L','percent'][0],50)
        self.assertEqual(z['fpr1','lapd_Q_FPR','percent'][0],0)
        self.assertEqual(z['AUROC','Q_J_QL','auc'][0],1.)
        out=list(s.results({'RAID':z,'HC3':z},'Q_available'))
        self.assertEqual(sum(k['primary'] for k in out),1)
        self.assertEqual(max(abs(k['point']) for k in out if k['dataset']=='HC3_minus_RAID'),0)
    def test_montecarlo(self):
        rng=np.random.default_rng(8)
        x=rng.normal(size=(17,2,2,6))
        x[:,1]=x[:,0]
        c=rng.normal(size=(60,6))
        h=rng.normal(size=(20,6))
        cuts=dict(lapd_Q=1,fast_Q=4,lapd_L=1,fast_L=1)
        labs=[np.arange(len(t))%3 for t in (x,c,h)]
        z=s.simulate(x,c,h,labs,'QS','QLS',cuts,40,5)
        self.assertTrue(np.allclose(z['fpr1','Q_minus_S_J_QL','pct_or_pp'],0))
        for j,k in enumerate(['lapd_Q','fast_Q','lapd_L','fast_L','lapd_S','fast_S']):
            a=(x[:,0,:,j]>np.quantile(c[:,j],.99)).mean(axis=0)
            self.assertAlmostEqual(z['fpr1','Q_'+k+'_delta','pct_or_pp'][0],(a[1]-a[0])*100)
            p=(x[:,0,1,j,None]>h[:,j]).mean()
            self.assertAlmostEqual(z['AUROC','Q_'+k+'_on','auc'][0],p)
            self.assertTrue(np.allclose(z['fpr1','Q_'+k+'_delta','pct_or_pp'],
                z['fpr1','Q_'+k+'_gained','percent']-z['fpr1','Q_'+k+'_lost','percent']))
    def test_white(self):
        raw=dict(answer='ok '*150,natural=True,condition='ON100',raw_output='<think>\n\n</think>ok')
        a=r.eligibility(raw,'whitespace')
        self.assertTrue(a['eligible'])
        self.assertFalse(a['valid_trace'])
        raw.update(answer=raw['answer']+'</think>')
        self.assertFalse(r.eligibility(raw,'long_text')['eligible'])
    def test_cache(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.json'
            self.assertEqual(r.cache(p,[1],lambda:[3]),[3])
            self.assertEqual(r.cache(p,[1]),[3])
            with self.assertRaises(ValueError): r.cache(p,[2])
    def test_common_topics(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            work=root/'private'
            rows=[dict(qid=str(i),dataset='HC3',domain='x',role=role) for i,role in enumerate(
                ('formal','formal','calibration','human_test'))]
            for row in rows[:2]:
                q=row['qid']
                for g in 'QS':
                    for m in s.MODES:
                        raw=dict(answer='body '*175,natural=not(q=='0' and g=='S' and m=='ON100'),
                                 condition=m,raw_output='<think>yes</think>body' if m=='ON100' else 'body',
                                 qid=q,dataset='HC3',domain='x',seed=r.seed_for('p01g-v1',g,q,m))
                        raw['audit']=r.eligibility(raw,'short_text')
                        r.cache(r.cachepath(work,row,g,m),['sig',g,m,q],lambda:raw)
                        for sc in 'QLS':
                            key=r.f.digest(r.window(r.clean(raw['answer'])[0],150))
                            r.cache(r.scorepath(work,sc,row,g,m),['sig',sc,g,m,q,key],lambda:[2,4])
            with patch.object(r,'people',return_value={'2':[0,0],'3':[1,1]}):
                q=r.dataset(root,rows,'HC3','Q','QL','sig')
                qs=r.dataset(root,rows,'HC3','QS','QLS','sig')
                self.assertEqual(q[0].shape,(2,1,2,4))
                self.assertEqual(qs[0].shape,(1,2,2,6))

if __name__=='__main__': unittest.main()
