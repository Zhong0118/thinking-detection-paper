import csv
from itertools import product
import unittest

import numpy as np
import torch

from audit import REPORT, chooser, panel
from mechanism import split_change
from moments import moments
from precision import gap
from repeat import risk


def rows(name):
    with (REPORT/(name+'.csv')).open() as stream:
        return list(csv.DictReader(stream))


class AnalysisTests(unittest.TestCase):
    def test_exact_enumeration(self):
        p = np.array([[.3,.5,.2],[.1,.65,.25]])
        b = np.log(p)
        u = np.log([[.7,.2,.1],[.3,.5,.2]])
        got = moments(torch.tensor(b[None]),torch.tensor(u[None]),torch.tensor([[1,2]]))
        for name,phi in dict(fast=u,align=u-b,weighted=-u*u,lapd=-u*(u-b)).items():
            w,z = zip(*[(p[0,i]*p[1,j],phi[0,i]+phi[1,j]) for i,j in product(range(3),repeat=2)])
            mu = np.average(z,weights=w)
            sd = np.sqrt(np.average((z-mu)**2,weights=w))
            self.assertAlmostEqual(got[name]['sd'],sd,places=5)
            self.assertAlmostEqual(got[name]['z'],(phi[0,1]+phi[1,2]-mu)/sd,places=5)

    def test_ties(self):
        x = np.ones((3,2,1))
        h = np.ones((10,1))
        r = next(panel('s','d','w','Q',['d'],x,h,h,['a']*3))
        self.assertEqual((r['off'],r['fp'],r['auc_on']),(0,0,.5))
        self.assertAlmostEqual(r['tail_off'],r['alpha']/2)

    def test_split(self):
        a,b = split_change(np.array([[1.,2.],[2.,3.]]),np.array([[1.,2.],[2.,2.]]))
        np.testing.assert_allclose(a+b,[0,.5])

    def test_select_and_risk(self):
        train = np.array([[.9,.9,.8],[.1,.7,1.]])
        np.testing.assert_allclose(chooser(train),[[.5,.5,0],[0,0,1],[0,0,1]])
        sample = np.array([[[1,0,0],[1,0,1],[1,1,1],[0,0,0]]],bool)
        np.testing.assert_allclose(risk(sample),[[.5],[0]])
        x = np.array([[[[1,0],[0,1]],[[1,1],[1,1]]]])
        np.testing.assert_allclose(gap(x,np.array([[.5,.5]])),[-1])

    def test_old_anchors(self):
        g = [v for v in rows('g_rates') if v['scope']=='Q_available' and v['domain']=='ALL'
             and v['alpha']=='0.01' and v['det']=='lapd_Q']
        self.assertEqual([sum(int(r[k]) for r in g) for k in ('n','lost','gained')],[240,41,15])
        j = [v for v in rows('paired_intervals') if v['scope']=='Q_available' and v['dataset']=='macro'
             and v['metric']=='delta_0.01' and v['contrast']=='J_QL']
        self.assertAlmostEqual(float(j[0]['point']),34/240)
        for r in rows('g_rates')+rows('p01_rates'):
            self.assertAlmostEqual(float(r['delta'])*int(r['n']),int(r['gained'])-int(r['lost']))
            self.assertAlmostEqual(float(r['fpr'])*int(r['held']),int(r['fp']))

    def test_sources(self):
        for v in rows('external_filter'):
            n = lambda key: int(v.get(key) or 0)
            self.assertEqual(n('input'),sum(n(k) for k in ('eligible','context','answer','date','license')))
            self.assertEqual(n('eligible'),sum(n(k) for k in ('kept','duplicate','old','author')))
        for v in rows('external_counts'):
            self.assertEqual(int(v['total']),sum(int(v[k]) for k in ('calibration','human_test','prompt')))
        self.assertTrue(all(r['distinct']=='True' for r in rows('templates')))

    def test_rescore(self):
        checks = [v for v in rows('implementation') if v['scope']=='QS_common']
        self.assertEqual(sum(int(v['texts']) for v in checks if v['statistic']=='fast'),239*2*2*3)
        for v in checks:
            if v['statistic']=='fast':
                self.assertLess(float(v['max_err']),1e-4)
            self.assertGreater(float(v['rho']),.99)
        values = {(r['scope'],r['gen'],r['dataset'],r['scorer'],r['term'],r['metric']):float(r['point'])
                  for r in rows('mechanism')}
        for key,val in values.items():
            if key[-1]=='change':
                self.assertAlmostEqual(val,values[key[:-1]+('numerator',)]+values[key[:-1]+('scale',)])
        self.assertAlmostEqual(values['Q_available','Q','macro','Q','fast','down'],190/240)


if __name__=='__main__':
    unittest.main()
