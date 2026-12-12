"""Synthetic-only tests for P01f. No model, storage or network access required."""
import unittest
from itertools import product
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
import joint as j


def synthetic():
    rng = np.random.default_rng(591)
    labels = [np.array(list(s)) for s in ('baba','ababa','babaaaaabbba','aaabababaabb')]
    x = rng.normal(size=(9,2))
    h = rng.normal(size=len(labels[3]))
    c = rng.normal(size=len(labels[2]))
    data = {}
    for ctx,f,a in product(j.CTX,'QLS',j.ALGS):
        data[ctx,f,a] = (c,h,x[:4] if f=='S' else x)
    return data,labels,np.arange(11)


class JointChecks(unittest.TestCase):
    def test_roc_ties(self):
        rng = np.random.default_rng(5)
        for h,x in [(np.ones(120),np.ones((44,2))),
                    (rng.integers(6,size=115),rng.integers(6,size=(33,2))),
                    (rng.normal(size=133),rng.normal(size=(10,2)))]:
            hi=rng.integers(len(h),size=(11,len(h)))
            xi=rng.integers(len(x),size=(11,len(x)))
            for end in (.01,.171,1.):
                auc,low=j.roc_values(h,x,hi,xi,end)
                for row,col in product(range(len(hi)),(0,1)):
                    y=np.r_[np.zeros(len(h)),np.ones(len(x))]
                    z=np.r_[h[hi[row]],x[xi[row],col]]
                    f,t,_=roc_curve(y,z,drop_intermediate=False)
                    r=np.searchsorted(f,end,'right')
                    fx=np.r_[f[:r],end]
                    tx=np.r_[t[:r],np.interp(end,f,t)]
                    self.assertAlmostEqual(roc_auc_score(y,z),auc[row,col])
                    self.assertAlmostEqual(np.sum((tx[:-1]+tx[1:])*np.diff(fx))/(2*end), low[row,col])

    def test_draws_and_nesting(self):
        data,labels,keep=synthetic()
        hist=j.simulate(data,labels,keep,21,90,batch=8)
        for tag in j.HELD:
            a,b,c=[hist[tag,g,'P0','Q','fast'] for g in j.COHORTS]
            np.testing.assert_allclose(a,(4*b+5*c)/9, atol=1e-12)
            self.assertGreater(np.std(a[:,0]),0)
            self.assertEqual(a.shape,(22,12))
        a,b=[hist[tag,'M2','P0','Q','fast'] for tag in j.HELD]
        np.testing.assert_array_equal(a[:,4:8],b[:,4:8])
        for result in j.contrasts(hist).values():
            np.testing.assert_allclose(result,0,atol=1e-12)

    def test_direction_and_strict_ties(self):
        data,labels,keep=synthetic()
        for k in data:
            c,h,x=data[k]
            x=np.zeros_like(x)
            if k==('P0','Q','lapd'):
                x[:,0]=1
            if k==('P1a','S','lapd'):
                x[:,0]=1
            data[k]=np.zeros_like(c),np.zeros_like(h),x
        hist=j.simulate(data,labels,keep,10,200)
        v=j.contrasts(hist)
        for k,expected in [(('M2','P0','L','J'),1),(('M2','P0_minus_P1a','L','J'),1),
                           (('M3','P1a','S_minus_L','J'),-1)]:
            np.testing.assert_array_equal(v[('original',*k)][:,0],expected)
        z=hist['original','M2','P0','Q','lapd'][0]
        np.testing.assert_array_equal(z[:6],[0,0,0,0,1,0])
        both=j.contrast_rows({'RAID':v,'HC3':{k:np.zeros_like(x) for k,x in v.items()}})
        r=j.unique(both,dataset='equal',held='original',cohort='M2',context='P0',
                   external='L',contrast='J',metric='TPR_1pct')
        self.assertEqual(r['estimate'],50)
        self.assertEqual(r['units'],'pp')

    def test_output_shapes(self):
        data,labels,keep=synthetic()
        hist=j.simulate(data,labels,keep,15,411)
        cells=list(j.cell_rows('RAID',hist,labels,keep))
        self.assertEqual(len(cells),2*2*2*(2*3+1)*4)
        margins,curves=j.diagnostics('RAID',data,labels,keep)
        for r in curves:
            self.assertAlmostEqual(r['delta_pp'],100*(r['gained']-r['lost'])/r['n'])
        self.assertEqual(len(margins),28*2*4)
        for row in margins:
            if row['series'] not in j.MODES: continue
            cell = next(r for r in curves if all(r[k]==row[k] for k in ('dataset','cohort','context','scorer','algorithm','target')))
            for label in ('lost','gained'):
                self.assertEqual(cell[label],row[label+'_n'])
                self.assertLessEqual(row[label+'_near_n'],cell[label])
        with self.assertRaises(ValueError):
            j.unique(cells, dataset='RAID')

if __name__=='__main__':
    unittest.main()
